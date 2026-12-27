// Tree traversal. Finds, for every target group in a slice, the nodes that interact through
// expansions (the far list) and those that must be evaluated at each particle (the near list).
//
// A whole subgroup of neighbouring target groups walks the tree as one packet sharing a single
// node pointer, so each node is fetched once and broadcast to all lanes. A lane that is done
// with a subtree the others still need sleeps until the packet leaves it. Traversal time is
// mostly latency, so siblings are fetched together and never revisited: one bit per level is
// all the stack there is.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> node: array<mat2x4f>;  // element h: the children of h
@group(0) @binding(2) var<storage, read> group_sphere: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> list_len: array<vec2u>;  // far, near
@group(0) @binding(4) var<storage, read_write> pool: array<u32>;
@group(0) @binding(5) var<storage, read_write> tally: Tally;
@group(0) @binding(6) var<storage, read_write> strays: array<u32>;
@group(0) @binding(7) var<storage, read> pull: array<f32>;
@group(0) @binding(8) var<storage, read> cell: array<Cell>;     // looked at only if WEIGHED

struct Slice { first: u32, count: u32, index: u32, pad: u32 };
var<immediate> slice: Slice;

// Appends to a list. If the pool runs dry, everything further goes to one spare chunk past its
// end that is never read; `peak` then tells the CPU to use smaller slices.
fn push(cursor: ptr<function, u32>, entry: u32) {
    if *cursor % CHUNK == CHUNK_ENTRIES {
        let chunk = 2u * slice.count + atomicAdd(&tally.chunks[slice.index], 1u);
        atomicMax(&tally.peak, chunk + 1u);
        let next = min(chunk, POOL_CHUNKS);
        pool[*cursor] = next;
        *cursor = next * CHUNK;
    }
    pool[*cursor] = entry;
    *cursor += 1u;
}

@compute @workgroup_size(64)
fn walk(@builtin(global_invocation_id) id: vec3u) {
    let slot = id.x;
    let idle = slot >= slice.count;
    let g = slice.first + min(slot, slice.count - 1u);
    let target_ = group_sphere[g];
    let limit = P.tolerance * pull[g];

    var far_out = 2u * slot * CHUNK;
    var near_out = far_out + CHUNK;
    var far_len = 0u;
    var near_len = 0u;
    var leaves = 0u;
    var nodes = 0u;
    var run = 0u;           // pending run of consecutive near leaves, packed like a list entry

    // The packet's state, identical in every lane of the subgroup:
    var h = 1u;             // the node whose children are examined next
    var pending = 0u;       // bit L: some lane has yet to open the right child of h's ancestor at level L
    // This lane's own:
    var awake = !idle;      // it opened h itself
    var mine = 0u;          // the bits of `pending` that are due to it

    loop {
        let level = firstLeadingBit(h);
        let left = 2u * h;
        let children = node[h];
        // The last node of a level can lack a right sibling.
        let has_right = ((left + 1u) << (P.height - level - 1u)) < P.leaf_end;
        var open = vec2<bool>(false);
        for (var c = 0u; c < 2u; c++) {
            if !awake || (c == 1u && !has_right) { continue; }
            let s = children[c];
            var rarity = f32(2u << level);
            if WEIGHED {
                let m = cell[left + c].m;
                if m == 0.0 { continue; }
                rarity = TOTAL_MASS / m;
            }
            let r = target_.xyz - s.xyz;
            if far_enough(s.w + target_.w, dot(r, r), rarity, limit) {
                push(&far_out, left + c);
                far_len += 1u;
            } else if left >= P.leaf_base {
                let k = left + c - P.leaf_base;
                leaves += 1u;
                let run_len = run >> LIST_RUN_SHIFT;
                if run_len != 0u && run_len < LIST_RUN_MAX && (run & 0xffffffu) + run_len == k {
                    run += 1u << LIST_RUN_SHIFT;
                } else {
                    if run_len != 0u {
                        push(&near_out, run);
                        near_len += 1u;
                    }
                    run = k | (1u << LIST_RUN_SHIFT);
                }
            } else {
                open[c] = !(s.w < 0.7 * target_.w && left < (P.leaf_base >> 1u)
                    && fits(g, s, rarity, limit));
                if !open[c] {
                    push(&near_out, (left + c) | LIST_IS_NODE);
                    near_len += 1u;
                    nodes += 1u;
                }
            }
        }

        // A group with outliers can engulf a dense core and would then sum over all of it.
        // Give up on such strays; `stray.wgsl` treats their particles one by one.
        if leaves + nodes > P.near_limit {
            awake = false;
            mine = 0u;
            open = vec2<bool>(false);
        }

        let go_left = subgroupAny(open.x);
        let go_right = subgroupAny(open.y);
        if go_left {
            if go_right {
                pending |= 1u << level;
                mine = insertBits(mine, u32(open.y), level, 1u);
            }
            h = left;
            awake = open.x;
        } else if go_right {
            h = left + 1u;
            awake = open.y;
        } else {
            // Back up to the deepest ancestor with an unopened right child.
            if pending == 0u { break; }
            let up = firstLeadingBit(pending);
            pending ^= 1u << up;
            h = 2u * (h >> (level - up)) + 1u;
            awake = extractBits(mine, up, 1u) != 0u;
        }
    }

    if idle { return; }
    if leaves + nodes > P.near_limit {
        strays[atomicAdd(&tally.strays, 1u)] = g;
        list_len[slot] = vec2u(0u);
        return;
    }
    if run != 0u {
        push(&near_out, run);
        near_len += 1u;
    }
    list_len[slot] = vec2u(far_len, near_len);
    atomicAdd(&tally.far, far_len);
    atomicAdd(&tally.leaves, leaves);
    atomicAdd(&tally.nodes, nodes);
}

// A sparse group can be large enough to engulf small dense nodes, which would then open all the
// way down. Accept those particle by particle instead, judging by the group's four sub-nodes so
// that no particle has to be loaded. (For nodes of two leaves direct summation is just as cheap,
// and exact.)
fn fits(g: u32, s: vec4f, rarity: f32, limit: f32) -> bool {
    let sub = (P.leaf_base + g * (NT / NS)) >> (SUB_SHIFT + 1u);
    let a = node[sub];
    let b = node[sub + 1u];
    let gap = min(min(distance(a[0].xyz, s.xyz) - a[0].w, distance(a[1].xyz, s.xyz) - a[1].w),
                  min(distance(b[0].xyz, s.xyz) - b[0].w, distance(b[1].xyz, s.xyz) - b[1].w));
    return gap > 0.0 && far_enough(s.w, gap * gap, rarity, limit);
}
