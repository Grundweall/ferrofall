// Leapfrog kick and drift. Also maintains each body's estimate of its distance to neighbours,
// which the renderer uses as smoothing length and density. It lives in the upper bits of the
// tag and follows the size of the tree's groups with some inertia, because a body's group
// changes from step to step.

@group(0) @binding(0) var<storage, read> acc: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;  // w: tag
@group(0) @binding(3) var<storage, read> group_sphere: array<vec4f>;

// `background` is the linear outward term that cancels the mean density in comoving runs.
struct Imm { n: u32, kick: f32, drift: f32, background: f32 };
var<immediate> imm: Imm;

@compute @workgroup_size(256)
fn kick_drift(@builtin(global_invocation_id) id: vec3u) {
    for (var k = 0u; k < 4u; k++) {
        let i = id.x * 4u + k;
        if i >= imm.n { return; }
        let x = pos[i].xyz;
        let v = vel[i].xyz + imm.kick * (acc[i].xyz + imm.background * x);
        let tag = u32(vel[i].w);
        let old = f32(tag >> TAG_SPACING_SHIFT);
        let now = (log2(max(SPACING_PER_RADIUS * group_sphere[i / GROUP].w, 1e-9)) + 16.0) * 64.0;
        let spacing = u32(clamp(round(old + 0.1 * (now - old)), 0.0, 2047.0));
        let low = tag & ((1u << TAG_SPACING_SHIFT) - 1u);
        vel[i] = vec4f(v, f32(spacing << TAG_SPACING_SHIFT | low));
        pos[i] = vec4f(x + imm.drift * v, pos[i].w);
    }
}
