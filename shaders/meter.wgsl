// Light meter: the flux-weighted mean log brightness of the image. Weighting by flux makes it
// indifferent to how much black sky surrounds the object, hence to zooming out.

@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> meter: Meter;
struct Meter { log_level: f32, ready: u32 };

struct Imm {
    follow: f32,   // how far to move towards the new reading, 0..1
    dimmest: f32,  // lowest reading to act on
};
var<immediate> imm: Imm;

const LANES = 256u;
var<workgroup> parts: array<vec2f, LANES>;

@compute @workgroup_size(LANES)
fn measure(@builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(image);
    var sum = vec2f(0.0);
    for (var i = lane; i < size.x * size.y; i += LANES) {
        let c = textureLoad(image, vec2u(i % size.x, i / size.x), 0).rgb;
        let l = dot(c, vec3f(1.0 / 3.0));
        if l > 0.0 { sum += vec2f(l * log(l), l); }
    }
    parts[lane] = sum;
    workgroupBarrier();
    if lane == 0u {
        var total = vec2f(0.0);
        for (var i = 0u; i < LANES; i++) { total += parts[i]; }
        if total.y > 0.0 {
            let reading = max(total.x / total.y, log(max(imm.dimmest, 1e-20)));
            meter.log_level = select(reading, mix(meter.log_level, reading, imm.follow), meter.ready != 0u);
            meter.ready = 1u;
        }
    }
}
