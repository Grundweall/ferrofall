// Turns bodies into splats: normalised kernels whose size follows the distance to a body's
// neighbours. That makes the picture an adaptive density estimate, showing smooth surface
// brightness instead of shot noise.
//
// Large kernels would cost a fortune at full resolution. The render target is therefore an atlas
// holding the image at full, half, quarter, ... resolution, and each body goes to the level where
// its kernel is a few pixels across. `image.wgsl` adds the levels up. That makes the cost per
// body independent of kernel size, and one draw call covers all levels.
//
// Doing this in a compute pass lets bodies that are hidden or off screen drop out before they
// reach the rasteriser, and lets those that nearly coincide on screen share a splat.

struct View {
    clip: mat4x4f,
    size: vec2f,        // image size in pixels
    atlas: vec2f,       // atlas size in pixels
    focal: f32,         // pixels per unit slope
    drift: f32,         // bodies are drawn at pos + drift * vel
    smoothing: f32,     // kernel radius over the distance to neighbours
    gain: f32,          // brightness per unit of mass per area
    dark: f32,          // brightness of dark matter relative to stars of the same mass
    speed: f32,         // reciprocal of the speed scale
    density: vec2f,     // log2 spacing at the thin and dense ends of the colour ramp
    coloring: u32,
    count: u32,
    emphasis: f32,      // exponent of an extra weight on dense regions
    light: f32,         // if not zero, all bodies shine as if they had this mass
    levels: array<vec4f, LEVELS>,  // xy: origin of each level in the atlas
};
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;
// Centre and radius in atlas pixels, and light: (x, y, rg as f16, b and radius as f16)
@group(0) @binding(3) var<storage, read_write> splats: array<vec4u>;

struct Draw {
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
    visible: atomic<u32>,
    stream: u32,
};
@group(0) @binding(4) var<storage, read_write> draw: Draw;

const LANES = 128u;
const LEAF = 4u;
const MIN_RADIUS = 1.6;  // pixels; anything smaller would alias
const MAX_RADIUS = 2.0 * MIN_RADIUS;

struct Splat {
    at: vec2f,      // centre in atlas pixels
    radius: f32,    // the same, at the splat's level; zero if there is nothing to see
    level: f32,
    light: vec3f,   // integrated over the kernel
};

@compute @workgroup_size(LANES)
fn project(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    var s: array<Splat, LEAF>;
    for (var k = 0u; k < LEAF; k++) { s[k] = make(id.x * LEAF + k); }
    let one = merge(s);
    if one.radius > 0.0 {
        s = array<Splat, LEAF>(one, nothing(), nothing(), nothing());
    }

    var count = 0u;
    for (var k = 0u; k < LEAF; k++) { count += u32(s[k].radius > 0.0); }
    let rank = subgroupExclusiveAdd(count);
    let total = subgroupAdd(count);
    var first = 0u;
    if lane == 0u { first = atomicAdd(&draw.visible, total); }
    var slot = subgroupBroadcastFirst(first) + rank;
    for (var k = 0u; k < LEAF; k++) {
        if s[k].radius > 0.0 {
            splats[slot] = pack(s[k]);
            slot++;
        }
    }
}

fn nothing() -> Splat { return Splat(vec2f(0.0), 0.0, 0.0, vec3f(0.0)); }

// The kernel (1 - r^2)^2 integrates to pi/3 over the unit disk.
fn pack(s: Splat) -> vec4u {
    let peak = min(s.light * (3.0 / 3.14159265 / (s.radius * s.radius)), vec3f(6e4));
    return vec4u(bitcast<vec2u>(s.at), pack2x16float(peak.rg), pack2x16float(vec2f(peak.b, s.radius)));
}

// One splat in place of a leaf's, if all centres lie within a kernel of their mean. It keeps the
// light, the centroid and the second moment, so the picture hardly changes, but dense regions
// need far fewer splats.
fn merge(s: array<Splat, LEAF>) -> Splat {
    var weight = 0.0;
    var light = vec3f(0.0);
    var at = vec2f(0.0);
    var level = -1.0;
    var same = true;
    for (var k = 0u; k < LEAF; k++) {
        if s[k].radius > 0.0 {
            let w = dot(s[k].light, vec3f(1.0));
            weight += w;
            light += s[k].light;
            at += w * s[k].at;
            same &= level < 0.0 || level == s[k].level;
            level = s[k].level;
        }
    }
    if !same || weight == 0.0 { return nothing(); }
    at /= weight;
    var spread = 0.0;
    var moment = 0.0;
    var smallest = MAX_RADIUS;
    for (var k = 0u; k < LEAF; k++) {
        if s[k].radius > 0.0 {
            let d = s[k].at - at;
            let w = dot(s[k].light, vec3f(1.0)) / weight;
            // The mean square distance from the centre of a kernel is a quarter of its radius squared.
            moment += w * (dot(d, d) + 0.25 * s[k].radius * s[k].radius);
            spread = max(spread, dot(d, d));
            smallest = min(smallest, s[k].radius);
        }
    }
    let radius = 2.0 * sqrt(moment);
    if spread > smallest * smallest { return nothing(); }
    if radius <= MAX_RADIUS { return Splat(at, radius, level, light); }
    // It outgrew its level; the next one has pixels twice as large.
    let next = level + 1.0;
    if next >= f32(LEVELS) { return nothing(); }
    let moved = view.levels[u32(next)].xy + 0.5 * (at - view.levels[u32(level)].xy);
    return Splat(moved, 0.5 * radius, next, 0.25 * light);
}

// The vertex shader draws distant stretches of the list in turn; see there.
@compute @workgroup_size(1)
fn finish() {
    draw.stream = (atomicLoad(&draw.visible) + STREAMS - 1u) / STREAMS;
    draw.vertices = 3u * STREAMS * draw.stream;
    draw.instances = 1u;
}

fn make(i: u32) -> Splat {
    let hidden = nothing();
    let v = vel[i];
    let tag = u32(v.w);
    let color = emission(tag, length(v.xyz));
    if dot(color, color) == 0.0 || marked(tag, FILLER) { return hidden; }
    let p = pos[i];
    let mass = select(p.w, view.light, view.light > 0.0);
    let landmark = marked(tag, LANDMARK);
    let c = view.clip * vec4f(p.xyz + view.drift * v.xyz, 1.0);
    if c.w < 1e-3 { return hidden; }

    let spacing = exp2(f32(tag >> TAG_SPACING_SHIFT) / 64.0 - 16.0);
    let scale = view.focal / c.w;  // pixels per unit length at the body's depth
    let own = select(view.smoothing * spacing * scale, LANDMARK_SIZE * view.size.y, landmark);
    let ideal = max(own, MIN_RADIUS);
    let level = clamp(ceil(log2(ideal / (2.0 * MIN_RADIUS))), 0.0, f32(LEVELS - 1u));
    let radius = min(ideal, 2.0 * MIN_RADIUS * exp2(level));

    let centre = (c.xy / c.w * vec2f(0.5, -0.5) + 0.5) * view.size;
    if any(abs(centre - 0.5 * view.size) > 0.5 * view.size + radius) { return hidden; }
    let at = view.levels[u32(level)].xy + centre * exp2(-level);
    if landmark {
        let r = radius * exp2(-level);
        return Splat(at, r, level, color * (LANDMARK_LIGHT * 3.14159265 / 3.0 * r * r));
    }

    // Coarser levels have fewer, larger pixels, but the same surface brightness. The largest
    // kernels do not get all the room they need and show only their share of the light.
    let shrink = scale * exp2(-level) * radius / ideal;
    return Splat(at, radius * exp2(-level), level, color * (mass * view.gain * shrink * shrink));
}

// Shades with a meaning of their own, in scenarios where light does not come with mass.
const FILLER = 0xffu;    // only there to fill up the last block
const LANDMARK = 0xfeu;  // an object of its own, drawn as a bright dot
const LANDMARK_SIZE = 0.008;   // radius of its kernel over the height of the image
const LANDMARK_LIGHT = 100.0;  // brightness at its centre; that of whole scenes is of order one

const HALO = 0u;
const DISK = 1u;
const BULGE = 2u;

fn marked(tag: u32, shade: u32) -> bool {
    return view.light > 0.0 && ((tag >> 5u) & 0xffu) == shade;
}

// Linear RGB emitted per unit mass.
fn emission(tag: u32, speed: f32) -> vec3f {
    let kind = tag & 3u;
    let origin = (tag >> 2u) & 7u;
    let shade = f32((tag >> 5u) & 0xffu) / 255.0;
    let light = select(1.0, view.dark, kind == HALO);
    if light == 0.0 { return vec3f(0.0); }
    // Single objects are white unless they have a speed or a group to show.
    let plain = view.coloring == 0u || view.coloring == 3u || (view.coloring == 1u && kind == 3u);
    if plain && marked(tag, LANDMARK) { return vec3f(0.9); }
    switch view.coloring {
        case 0u: { return light * stars(kind, shade); }
        case 1u: { return light * select(galaxy(origin), radius_ramp(shade), kind == 3u); }
        case 2u: { return light * speed_ramp(speed * view.speed); }
        default: {
            let log = f32(tag >> TAG_SPACING_SHIFT) / 64.0 - 16.0;
            let contrast = view.density.x - log;  // log2 of the density's cube root
            let weight = exp2(3.0 * view.emphasis * contrast);
            return light * weight * density_ramp(contrast / (view.density.x - view.density.y));
        }
    }
}

// Old, red bulge stars; a disk that gets younger and bluer outwards; and star clusters, where a
// few giants outshine everything else.
fn stars(kind: u32, shade: f32) -> vec3f {
    switch kind {
        case 0u: { return vec3f(0.30, 0.22, 0.75); }
        case 1u: {
            let old = vec3f(1.00, 0.74, 0.48);
            let young = vec3f(0.52, 0.70, 1.00);
            return mix(old, young, smoothstep(0.1, 0.75, shade));
        }
        case 2u: { return vec3f(1.00, 0.62, 0.33); }
        default: {
            if shade < 0.015 { return vec3f(30.0, 17.0, 8.0); }
            return mix(vec3f(1.00, 0.72, 0.48), vec3f(0.62, 0.77, 1.00), shade);
        }
    }
}

fn galaxy(origin: u32) -> vec3f {
    return array<vec3f, 8>(
        vec3f(1.00, 0.45, 0.12), vec3f(0.12, 0.50, 1.00), vec3f(0.35, 0.90, 0.30),
        vec3f(0.95, 0.22, 0.45), vec3f(0.62, 0.35, 1.00), vec3f(0.95, 0.85, 0.25),
        vec3f(0.20, 0.85, 0.80), vec3f(0.80, 0.80, 0.80))[origin];
}

fn ramp(t: f32, stops: array<vec3f, 5>) -> vec3f {
    let x = clamp(t, 0.0, 1.0) * 4.0;
    let i = min(u32(x), 3u);
    return mix(stops[i], stops[i + 1u], x - f32(i));
}

fn radius_ramp(t: f32) -> vec3f {
    return ramp(t, array<vec3f, 5>(
        vec3f(1.00, 0.80, 0.45), vec3f(1.00, 0.42, 0.16), vec3f(0.85, 0.18, 0.42),
        vec3f(0.42, 0.22, 0.90), vec3f(0.12, 0.45, 1.00)));
}

fn speed_ramp(t: f32) -> vec3f {
    return ramp(t, array<vec3f, 5>(
        vec3f(0.06, 0.14, 0.75), vec3f(0.08, 0.50, 0.85), vec3f(0.35, 0.85, 0.45),
        vec3f(1.00, 0.65, 0.12), vec3f(1.00, 0.16, 0.06)));
}

fn density_ramp(t: f32) -> vec3f {
    return ramp(t, array<vec3f, 5>(
        vec3f(0.03, 0.10, 0.42), vec3f(0.10, 0.24, 0.90), vec3f(0.55, 0.24, 0.85),
        vec3f(1.00, 0.42, 0.20), vec3f(1.00, 0.80, 0.48)));
}
