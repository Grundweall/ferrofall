// Rasterises the splats that `project.wgsl` prepared, adding up their light.

struct Draw {
    args: vec4u,
    visible: u32,
    stream: u32,
};
@group(0) @binding(0) var<storage, read> splats: array<vec4u>;
@group(0) @binding(1) var<storage, read> draw: Draw;
var<immediate> atlas: vec4f;  // size in pixels

struct Fragment {
    @builtin(position) at: vec4f,
    @location(0) offset: vec2f,  // from the centre, in units of the radius
    @location(1) @interpolate(flat) light: vec3f,
};

@vertex
fn place(@builtin(vertex_index) index: u32) -> Fragment {
    // One triangle circumscribing the unit disk per body.
    let corner = array<vec2f, 3>(vec2f(0.0, 2.0), vec2f(-1.7320508, -1.0), vec2f(1.7320508, -1.0))[index % 3u];
    // Overlapping splats must blend in order, so drawing neighbours back to back stalls the GPU.
    // The list follows the Hilbert curve; take distant stretches of it in turn instead.
    let k = index / 3u;
    let i = (k % STREAMS) * draw.stream + k / STREAMS;
    if i >= draw.visible { return Fragment(vec4f(0.0), vec2f(0.0), vec3f(0.0)); }

    let s = splats[i];
    let blue_radius = unpack2x16float(s.w);
    let at = bitcast<vec2f>(s.xy) + corner * blue_radius.y;
    let clip = at / atlas.xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    return Fragment(vec4f(clip, 0.0, 1.0), corner, vec3f(unpack2x16float(s.z), blue_radius.x));
}

@fragment
fn shade(in: Fragment) -> @location(0) vec4f {
    let k = max(1.0 - dot(in.offset, in.offset), 0.0);
    return vec4f(in.light * (k * k), 0.0);
}
