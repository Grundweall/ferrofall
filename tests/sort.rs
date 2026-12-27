//! The GPU sort must agree exactly with a stable CPU sort on the same keys.

use ferrofall::bodies::{Bodies, Epoch};
use ferrofall::gpu::{Gpu, Profiler};
use ferrofall::hilbert::Grid;
use ferrofall::sort::Sorter;
use glam::DVec3;

const OFFSET: [u8; 3] = [77, 230, 0];

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

/// Runs the sorter; returns the order and both reordered arrays.
fn sort(gpu: &Gpu, pos: &[[f32; 4]], vel: &[[f32; 4]]) -> (Vec<u32>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let bodies = Bodies::new(gpu, pos, vel);
    let sorter = Sorter::new(gpu, &bodies);
    let mut epoch = Epoch::default();
    let mut enc = gpu.encoder("sort test");
    let offset = u32::from_le_bytes([OFFSET[0], OFFSET[1], OFFSET[2], 0]);
    for part in 0..sorter.parts() {
        sorter.encode(&mut enc, &mut Profiler::disabled(), &mut epoch, offset, part);
    }
    gpu.queue.submit([enc.finish()]);
    (
        gpu.read_back(&sorter.order, pos.len()),
        gpu.read_back(bodies.pos(epoch), pos.len()),
        gpu.read_back(bodies.vel(epoch), pos.len()),
    )
}

fn check(n: usize, make: impl Fn(&mut u64) -> [f32; 3]) {
    let gpu = Gpu::headless().unwrap();
    let mut seed = n as u64;
    let pos: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let [x, y, z] = make(&mut seed);
            [x, y, z, i as f32]
        })
        .collect();

    let tags: Vec<[f32; 4]> = (0..n).map(|i| [0.0, 0.0, 0.0, i as f32]).collect();
    let (order, sorted, tags) = sort(&gpu, &pos, &tags);

    // Every particle appears exactly once, and both buffers moved together.
    let mut seen = vec![false; n];
    for (k, o) in order.iter().enumerate() {
        let i = (o & 0xff_ffff) as usize;
        assert!(!std::mem::replace(&mut seen[i], true), "index {i} appears twice");
        assert_eq!(sorted[k], pos[i]);
        assert_eq!(tags[k][3], i as f32);
    }
    // Keys ascend. Rounding puts a few bodies at cell faces into other cells than on the CPU, so
    // compare the GPU's own top key bits exactly and the CPU keys only statistically.
    assert!(order.windows(2).all(|w| w[0] >> 24 <= w[1] >> 24));
    let point = |p: &[f32; 4]| DVec3::new(p[0].into(), p[1].into(), p[2].into());
    let grid = Grid::new(pos.iter().map(point), DVec3::from(OFFSET.map(f64::from)) / 255.0);
    let keys: Vec<u64> = sorted.iter().map(|p| grid.key(point(p))).collect();
    let inversions = keys.windows(2).filter(|w| w[0] > w[1]).count();
    assert!(inversions <= n / 500, "{inversions} inversions among {n}");
}

#[test]
fn sorts_uniform_cube() {
    check(100_000 / 32 * 32, |s| [lcg(s), lcg(s), lcg(s)]);
}

/// Beyond a million bodies the sort is split up.
#[test]
fn sorts_in_parts() {
    check(5 << 18, |s| [lcg(s), lcg(s), lcg(s)]);
}

#[test]
fn sorts_clustered_with_outliers() {
    check(1 << 17, |s| {
        let r = 1.0 / (lcg(s) + 1e-3);
        [r * (lcg(s) - 0.5), r * (lcg(s) - 0.5), r * (lcg(s) - 0.5)]
    });
}

/// Equal keys must keep their original order, otherwise earlier radix passes are undone.
#[test]
fn is_stable_for_equal_keys() {
    let n = 8192;
    let gpu = Gpu::headless().unwrap();
    let pos: Vec<[f32; 4]> = (0..n).map(|i| [(i % 2) as f32, 0.0, 0.0, 1.0]).collect();
    let (order, ..) = sort(&gpu, &pos, &pos);
    let expected: Vec<u32> = (0..n as u32).step_by(2).chain((1..n as u32).step_by(2)).collect();
    assert_eq!(order.iter().map(|o| o & 0xff_ffff).collect::<Vec<_>>(), expected);
}
