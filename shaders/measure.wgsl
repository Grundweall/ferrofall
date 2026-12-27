// The sums behind the conservation diagnostics.

@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read> vel: array<vec4f>;
@group(0) @binding(2) var<storage, read> acc: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sums: array<array<f32, SUMS>>;

// `kick` brings the staggered velocities to the time of the positions.
struct Imm { n: u32, kick: f32, pad: f32, background: f32 };
var<immediate> imm: Imm;

const SUMS = 16u;
const LANES = 256u;
const BLOCK = 4096u;
var<workgroup> partial: array<array<f32, LANES>, SUMS>;

// Per-block sums; the CPU adds the blocks up in f64.
@compute @workgroup_size(LANES)
fn measure(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) {
    var kinetic = 0.0;
    var potential = 0.0;
    var momentum = vec3f(0.0);
    var spin = vec3f(0.0);
    var force = vec3f(0.0);
    var centre = vec3f(0.0);
    var pull2 = 0.0;
    var inertia = 0.0;
    for (var i = wid.x * BLOCK + lane; i < min((wid.x + 1u) * BLOCK, imm.n); i += LANES) {
        let p = pos[i];
        let a = acc[i];
        let v = vel[i].xyz + imm.kick * (a.xyz + imm.background * p.xyz);
        kinetic += 0.5 * p.w * dot(v, v);
        potential -= 0.5 * p.w * a.w;
        momentum += p.w * v;
        spin += p.w * cross(p.xyz, v);
        force += p.w * a.xyz;
        centre += p.w * p.xyz;
        pull2 += p.w * dot(a.xyz, a.xyz);
        inertia += p.w * dot(p.xyz, p.xyz);
    }
    partial[0][lane] = kinetic;     partial[1][lane] = potential;
    partial[2][lane] = momentum.x;  partial[3][lane] = momentum.y;  partial[4][lane] = momentum.z;
    partial[5][lane] = spin.x;      partial[6][lane] = spin.y;      partial[7][lane] = spin.z;
    partial[8][lane] = force.x;     partial[9][lane] = force.y;     partial[10][lane] = force.z;
    partial[11][lane] = centre.x;   partial[12][lane] = centre.y;   partial[13][lane] = centre.z;
    partial[14][lane] = pull2;      partial[15][lane] = inertia;
    workgroupBarrier();
    if lane < SUMS {
        var s = 0.0;
        for (var k = 0u; k < LANES; k++) { s += partial[lane][k]; }
        sums[wid.x][lane] = s;
    }
}
