// Groups the traversal gave up on: every particle walks the tree by itself and applies each
// accepted node on the spot. Costlier per particle than sharing lists, but there are few of them.
//
// Unlike in `walk.wgsl`, every lane goes its own way: these particles are too far from each other
// for a packet to share much.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> leaf: array<mat4x4f>;
@group(0) @binding(2) var<storage, read> node: array<mat2x4f>;
@group(0) @binding(3) var<storage, read> cell: array<Cell>;
@group(0) @binding(4) var<storage, read_write> tally: Tally;
@group(0) @binding(5) var<storage, read> strays: array<u32>;
@group(0) @binding(6) var<storage, read_write> acc: array<vec4f>;
@group(0) @binding(7) var<storage, read> pull: array<f32>;

@compute @workgroup_size(NT)
fn stray(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) teams: vec3u,
         @builtin(local_invocation_index) lane: u32) {
    // The dispatch size is fixed, so each workgroup takes every `teams`-th stray.
    let count = atomicLoad(&tally.strays);
    for (var k = wid.x; k < count; k += teams.x) {
        let i = strays[k] * NT + lane;
        acc[i] = field(leaf[i / 4u][i % 4u], P.tolerance * pull[strays[k]]);
    }
}

fn field(x: vec4f, limit: f32) -> vec4f {
    var f = vec4f(0.0, 0.0, 0.0, own_potential(x.w));
    var h = 1u;             // the node whose children are examined next
    var pending = 0u;       // bit L: the right child of h's ancestor at level L is still to be opened
    loop {
        let level = firstLeadingBit(h);
        let left = 2u * h;
        let children = node[h];
        let has_right = ((left + 1u) << (P.height - level - 1u)) < P.leaf_end;
        var open = vec2<bool>(false);
        for (var c = 0u; c < 2u; c++) {
            if c == 1u && !has_right { continue; }
            let s = children[c];
            var rarity = f32(2u << level);
            if WEIGHED {
                let m = cell[left + c].m;
                if m == 0.0 { continue; }
                rarity = TOTAL_MASS / m;
            }
            let r = x.xyz - s.xyz;
            if left >= P.leaf_base {
                let l = leaf[left + c - P.leaf_base];
                f += p2p(x.xyz, l[0]) + p2p(x.xyz, l[1]) + p2p(x.xyz, l[2]) + p2p(x.xyz, l[3]);
            } else if far_enough(s.w, dot(r, r), rarity, limit) {
                f += m2p(r, unpack_cell(cell[left + c]));
            } else {
                open[c] = true;
            }
        }

        if open.x {
            if open.y { pending |= 1u << level; }
            h = left;
        } else if open.y {
            h = left + 1u;
        } else {
            if pending == 0u { break; }
            let up = firstLeadingBit(pending);
            pending ^= 1u << up;
            h = 2u * (h >> (level - up)) + 1u;
        }
    }
    return f;
}
