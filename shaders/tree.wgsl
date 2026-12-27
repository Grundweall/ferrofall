// Upward pass: node centres, bounding radii and multipole moments.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> node: array<vec4f>;      // centre of mass, radius
@group(0) @binding(3) var<storage, read_write> cell: array<Cell>;
@group(0) @binding(4) var<storage, read_write> group_sphere: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> reach2: array<atomic<u32>>;  // squared radii, as bits
@group(0) @binding(6) var<storage, read_write> pull: array<f32>;

struct Level { first: u32, count: u32, span: u32, pad: u32 };
var<immediate> level: Level;

fn add_point(o: ptr<function, Moments>, m: f32, d: vec3f) {
    let md = m * d;
    let xx = md.x * d.x; let xy = md.x * d.y; let xz = md.x * d.z;
    let yy = md.y * d.y; let yz = md.y * d.z; let zz = md.z * d.z;
    (*o).xx += xx; (*o).xy += xy; (*o).xz += xz;
    (*o).yy += yy; (*o).yz += yz; (*o).zz += zz;
    (*o).xxx += xx * d.x; (*o).xxy += xx * d.y; (*o).xxz += xx * d.z;
    (*o).xyy += xy * d.y; (*o).xyz += xy * d.z; (*o).xzz += xz * d.z;
    (*o).yyy += yy * d.y; (*o).yyz += yy * d.z; (*o).yzz += yz * d.z; (*o).zzz += zz * d.z;
}

// Nodes small enough to build straight from their particles, giving exact bounding radii.
@compute @workgroup_size(128)
fn p2m(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= level.count { return; }
    let first = id.x * level.span;
    let last = min(first + level.span, P.n);

    // Sum relative to the first particle so the centre keeps full precision far from the origin.
    let base = pos[first].xyz;
    var m = 0.0;
    var c = vec3f(0.0);
    for (var i = first; i < last; i++) {
        let p = pos[i];
        m += p.w;
        c += p.w * (p.xyz - base);
    }
    if WEIGHED && m == 0.0 {
        for (var i = first; i < last; i++) { c += pos[i].xyz - base; }
        m = f32(last - first);
    }
    c = base + c / m;

    var o = Moments();
    var r2 = 0.0;
    for (var i = first; i < last; i++) {
        let p = pos[i];
        let d = p.xyz - c;
        r2 = max(r2, dot(d, d));
        o.m += p.w;
        add_point(&o, p.w, d);
    }
    let r = sqrt(r2);
    node[level.first + id.x] = vec4f(c, r);
    cell[level.first + id.x] = pack_cell(c, r, o);
}

// Shift a child's moments to the parent's centre.
fn m2m(o: ptr<function, Moments>, s: Moments, d: vec3f) {
    (*o).xx += s.xx; (*o).xy += s.xy; (*o).xz += s.xz;
    (*o).yy += s.yy; (*o).yz += s.yz; (*o).zz += s.zz;
    (*o).xxx += s.xxx + 3.0 * s.xx * d.x;
    (*o).xxy += s.xxy + s.xx * d.y + 2.0 * s.xy * d.x;
    (*o).xxz += s.xxz + s.xx * d.z + 2.0 * s.xz * d.x;
    (*o).xyy += s.xyy + s.yy * d.x + 2.0 * s.xy * d.y;
    (*o).xyz += s.xyz + s.xy * d.z + s.xz * d.y + s.yz * d.x;
    (*o).xzz += s.xzz + s.zz * d.x + 2.0 * s.xz * d.z;
    (*o).yyy += s.yyy + 3.0 * s.yy * d.y;
    (*o).yyz += s.yyz + s.yy * d.z + 2.0 * s.yz * d.y;
    (*o).yzz += s.yzz + s.zz * d.y + 2.0 * s.yz * d.z;
    (*o).zzz += s.zzz + 3.0 * s.zz * d.z;
    add_point(o, s.m, d);
}

@compute @workgroup_size(64)
fn m2m_level(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= level.count { return; }
    let h = level.first + id.x;
    let a = 2u * h;
    let b = a + 1u;
    // `span` is one past the last valid node of the child level: the right child may not exist.
    if b >= level.span {
        node[h] = node[a];
        cell[h] = cell[a];
        return;
    }
    let ca = node[a];
    let cb = node[b];
    let ma = unpack_cell(cell[a]);
    let mb = unpack_cell(cell[b]);
    let m = ma.m + mb.m;
    let ab = cb.xyz - ca.xyz;
    let massless = WEIGHED && m == 0.0;
    let da = -ab * select(mb.m / m, 0.5, massless);
    let db = ab * select(ma.m / m, 0.5, massless);
    var o = Moments();
    o.m = m;
    m2m(&o, ma, da);
    m2m(&o, mb, db);
    // This radius is only an upper bound, and its slack compounds from level to level; `groups`
    // and `radii` replace it with the exact one wherever it matters.
    let c = ca.xyz - da;
    let r = max(length(da) + ca.w, length(db) + cb.w);
    node[h] = vec4f(c, r);
    cell[h] = pack_cell(c, r, o);
    atomicStore(&reach2[h], 0u);
}

// Target groups expand about their bounding-box centre, which is tighter than the centre of
// mass and is free to choose because local expansions need no vanishing dipole.
//
// Each group also reports how far its particles reach from the centre of every ancestor node.
// Radii made by nesting the children's spheres would be a good deal larger.
@compute @workgroup_size(64)
fn groups(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= level.count { return; }
    let first = id.x * NT;
    var p: array<vec3f, NT>;
    for (var i = 0u; i < NT; i++) { p[i] = pos[first + i].xyz; }

    var lo = p[0];
    var hi = p[0];
    for (var i = 1u; i < NT; i++) {
        lo = min(lo, p[i]);
        hi = max(hi, p[i]);
    }
    let c = 0.5 * (lo + hi);
    group_sphere[id.x] = vec4f(c, sqrt(farthest2(&p, c)));

    // `first` is the heap index of this group's own node; climb to `span`, the coarsest node
    // index worth refining. Nodes above it are never accepted by anyone.
    for (var h = (level.first + id.x) >> 1u; h >= level.span; h >>= 1u) {
        atomicMax(&reach2[h], bitcast<u32>(farthest2(&p, node[h].xyz)));
    }
}

fn farthest2(p: ptr<function, array<vec3f, NT>>, c: vec3f) -> f32 {
    var r2 = 0.0;
    for (var i = 0u; i < NT; i++) {
        let d = (*p)[i] - c;
        r2 = max(r2, dot(d, d));
    }
    return r2;
}

@compute @workgroup_size(64)
fn radii(@builtin(global_invocation_id) id: vec3u) {
    let h = level.first + id.x;
    if h >= level.count { return; }
    let r2 = atomicLoad(&reach2[h]);
    if r2 != 0u { node[h].w = sqrt(bitcast<f32>(r2)); }
}

// The yardstick for errors in the forces on a group: the strongest pull that any node around it
// exerts at its own edge, in units of G times the total mass. The force on a particle is no good
// for that. In the middle of a galaxy it vanishes, but nothing there depends on such precision.
@compute @workgroup_size(64)
fn pulls(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= level.count { return; }
    // A body heavier than all the rest does not pull itself, so its share must not loosen the
    // limits for its own group.
    var heaviest = 0.0;
    if WEIGHED {
        for (var i = 0u; i < NT; i++) { heaviest = max(heaviest, pos[id.x * NT + i].w); }
    }
    var strongest = 0.0;
    for (var h = level.first + id.x; h > 0u; h >>= 1u) {
        let r = node[h].w;
        var share = 1.0 / f32(1u << firstLeadingBit(h));
        if WEIGHED { share = max(cell[h].m - heaviest, 0.0) / TOTAL_MASS; }
        strongest = max(strongest, share / (r * r + P.eps2));
    }
    pull[id.x] = strongest;
}
