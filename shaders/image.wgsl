// Everything between the splat atlas and the screen.

@group(0) @binding(0) var linear_clamp: sampler;
@group(0) @binding(1) var a: texture_2d<f32>;
@group(0) @binding(2) var b: texture_2d<f32>;
@group(0) @binding(3) var<uniform> look: Look;
@group(0) @binding(4) var<storage, read> meter: Meter;

struct Look {
    exposure: f32,      // multiplies the metered exposure
    contrast: f32,      // softening of the asinh stretch
    bloom: f32,         // fraction of the light that is scattered
    encode: u32,        // apply the sRGB curve here rather than in hardware
    size: vec2f,
    saturation: f32,
    time: f32,
};
struct Meter { log_level: f32, ready: u32 };

struct Imm { origin: vec2f, scale: vec2f };  // where a pass finds its atlas level
var<immediate> imm: Imm;

@vertex
fn cover(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Cubic B-spline interpolation of `t` at pixel position `x`, from four bilinear samples.
fn smooth_sample(t: texture_2d<f32>, x: vec2f) -> vec3f {
    let size = vec2f(textureDimensions(t));
    let i = floor(x - 0.5) + 0.5;
    let f = x - i;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    let w3 = f * f * f / 6.0;
    let w2 = 1.0 - w0 - w1 - w3;
    let s0 = w0 + w1;
    let s1 = w2 + w3;
    let p0 = (i - 1.0 + w1 / s0) / size;
    let p1 = (i + 1.0 + w3 / s1) / size;
    return s0.y * (s0.x * textureSampleLevel(t, linear_clamp, p0, 0.0).rgb
                 + s1.x * textureSampleLevel(t, linear_clamp, vec2f(p1.x, p0.y), 0.0).rgb)
         + s1.y * (s0.x * textureSampleLevel(t, linear_clamp, vec2f(p0.x, p1.y), 0.0).rgb
                 + s1.x * textureSampleLevel(t, linear_clamp, p1, 0.0).rgb);
}

// Atlas level at `imm.origin` in `a`, plus everything coarser, already combined in `b`.
@fragment
fn combine(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let own = textureLoad(a, vec2i(imm.origin + at.xy), 0).rgb;
    return vec4f(own + smooth_sample(b, at.xy * 0.5), 1.0);
}

// The coarsest atlas level stands alone.
@fragment
fn combine_last(@builtin(position) at: vec4f) -> @location(0) vec4f {
    return vec4f(textureLoad(a, vec2i(imm.origin + at.xy), 0).rgb, 1.0);
}

// Halves the resolution with a wide, alias-free filter (Jimenez 2014). `centre` is in pixels of `t`.
fn reduce(t: texture_2d<f32>, centre: vec2f) -> vec3f {
    let px = 1.0 / vec2f(textureDimensions(t));
    let uv = centre * px;
    var inner = vec3f(0.0);
    var cross_ = vec3f(0.0);
    var corner = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let s = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        let axis = select(vec2f(0.0, s.x), vec2f(s.x, 0.0), i < 2u);
        inner += textureSampleLevel(t, linear_clamp, uv + s * px, 0.0).rgb;
        cross_ += textureSampleLevel(t, linear_clamp, uv + 2.0 * axis * px, 0.0).rgb;
        corner += textureSampleLevel(t, linear_clamp, uv + 2.0 * s * px, 0.0).rgb;
    }
    let middle = textureSampleLevel(t, linear_clamp, uv, 0.0).rgb;
    return 0.125 * inner + 0.0625 * cross_ + 0.03125 * corner + 0.125 * middle;
}

// First bloom level: the finest atlas level reduced, plus the rest of the image as is.
@fragment
fn glow_first(@builtin(position) at: vec4f) -> @location(0) vec4f {
    // Splats are smooth on the scale of a pixel, so averaging 2 x 2 of them is good enough here.
    let corner = (imm.origin + at.xy * 2.0) / vec2f(textureDimensions(a));
    let fine = textureSampleLevel(a, linear_clamp, corner, 0.0).rgb;
    return vec4f(fine + textureLoad(b, vec2i(at.xy), 0).rgb, 1.0);
}

@fragment
fn glow_down(@builtin(position) at: vec4f) -> @location(0) vec4f {
    return vec4f(reduce(a, at.xy * 2.0), 1.0);
}

// Blended additively onto the next finer level.
@fragment
fn glow_up(@builtin(position) at: vec4f) -> @location(0) vec4f {
    return vec4f(smooth_sample(a, at.xy * 0.5), 1.0);
}

// Exposure, stretch and encoding. `a` is the atlas, `b` everything below full resolution, and
// `glow` the scattered light.
@group(0) @binding(5) var glow: texture_2d<f32>;

@fragment
fn display(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let sharp = textureLoad(a, vec2i(imm.origin + at.xy), 0).rgb + smooth_sample(b, at.xy * 0.5);
    let scattered = smooth_sample(glow, at.xy * 0.5) * (1.0 / f32(GLOW_LEVELS));
    let x = mix(sharp, scattered, look.bloom) * look.exposure * exp(-meter.log_level);

    // Colour-preserving asinh stretch (Lupton et al. 2004): linear for faint light, logarithmic
    // for bright, with the hue untouched throughout.
    let i = max(dot(x, vec3f(1.0 / 3.0)), 1e-9);
    let f = asinh(look.contrast * i) / asinh(look.contrast * WHITE);
    var c = x * (f / i);
    c = mix(vec3f(f), c, look.saturation);
    let peak = max(c.x, max(c.y, c.z));
    if peak > SHOULDER {
        // Approach the display's limit gently, and trade saturation for brightness as film does.
        let over = (peak - SHOULDER) / (1.0 - SHOULDER);
        let shown = 1.0 - (1.0 - SHOULDER) * exp(-over);
        let fade = 1.0 - exp(-0.3 * over);
        c = mix(c * (shown / peak), vec3f(shown), fade * fade);
    }
    c = max(c, vec3f(0.0));
    if look.encode != 0u {
        c = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308));
    }
    // Triangular dither hides banding in the dark gradients.
    let n = vec2f(noise(at.xy, look.time), noise(at.yx + 61.7, look.time));
    return vec4f(c + (n.x + n.y - 1.0) / 255.0, 1.0);
}

const WHITE = 40.0;  // brightness, relative to the metered level, that maps to white
const SHOULDER = 0.7;  // displayed value from which highlights are compressed

fn noise(p: vec2f, t: f32) -> f32 {
    return fract(52.9829189 * fract(dot(p + 5.588238 * t, vec2f(0.06711056, 0.00583715))));
}
