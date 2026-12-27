//! 3-D Hilbert curve keys (Skilling, AIP Conf. Proc. 707, 381, 2004).
//!
//! `shaders/sort.wgsl` holds the GPU version; tests check that the two agree.

use glam::DVec3;

/// Bits per axis; keys are `3 * BITS` = 39 bits wide.
pub const BITS: u32 = 13;
/// Room to slide the bodies around in the curve's cube, relative to their extent.
pub const ROOM: f64 = 0.25;
/// Widest cells that still tell neighbours apart, in units of `r / n^(1/3)` for bodies that are
/// typically `r` from the centre. That is a quarter of the distance between them.
pub const COARSEST: f64 = 0.4;
/// Typical distances from the centre within which all cells are about the same size.
pub const EVEN: f64 = 4.0;

/// Assigns the bodies to cells of the curve's cube.
///
/// The cells divide the bodies' extent evenly, unless that made them wider than [`COARSEST`]
/// because some bodies have been flung far out. Whole galaxy cores would then share a cell, their
/// tree groups would overlap at random, and the solver would slow down several times over. So
/// bodies beyond the main part are pulled in for this purpose, the further out the more. That
/// makes the cells out there longer than wide, which costs a little too; hence it is never done
/// more than necessary.
pub struct Grid {
    /// Bodies at a distance `r` move in by a factor `(1 + onset r^2)^-pull`.
    onset: f64,
    pull: f64,
    origin: DVec3,
    /// Cells per unit length.
    scale: f64,
}

impl Grid {
    /// `points` are relative to the centre of mass. Each component of `offset`, from zero to one,
    /// says how much of the [`ROOM`] along that axis lies before the bodies.
    pub fn new(points: impl ExactSizeIterator<Item = DVec3>, offset: DVec3) -> Self {
        let n = points.len() as f64;
        let (mut lo, mut hi, mut logs) = (DVec3::ZERO, DVec3::ZERO, 0.0);
        for p in points {
            (lo, hi) = (lo.min(p), hi.max(p));
            logs += (p.length_squared() + 1e-18).log2();
        }
        let cells = f64::from(1u32 << BITS);
        let typical = (0.5 * logs / n).exp2();
        let widest = 0.5 * cells * COARSEST * typical / (n.cbrt() * (1.0 + ROOM));
        let reach = hi.max(-lo).max_element().max(1e-20);
        let onset = (EVEN * typical).powi(-2);
        let pull = (reach / widest).log2().max(0.0) / (1.0 + onset * reach * reach).log2();
        // The outermost body on each axis counts as if it were right on it.
        let near = |v: f64| v * (1.0 + onset * v * v).powf(-pull);
        let (lo, hi) = (lo.map(near), hi.map(near));

        let size = (hi - lo).max_element().max(1e-20);
        let origin = 0.5 * (lo + hi) - 0.5 * size - ROOM * size * offset;
        Self { onset, pull, origin, scale: cells / ((1.0 + ROOM) * size) }
    }

    /// Key of the cell that a body at `p` belongs to.
    pub fn key(&self, p: DVec3) -> u64 {
        let last = f64::from((1u32 << BITS) - 1);
        key(self.locate(p).to_array().map(|v| v.clamp(0.0, last) as u32))
    }

    /// Where a body goes in the cube, in cells.
    fn locate(&self, p: DVec3) -> DVec3 {
        let near = p * (1.0 + self.onset * p.length_squared()).powf(-self.pull);
        self.scale * (near - self.origin)
    }
}

/// Distance along the Hilbert curve of a cell with `BITS`-bit coordinates.
pub fn key(cell: [u32; 3]) -> u64 {
    let mut x = cell;
    // Undo the excess rotations and reflections, coarsest level first.
    let mut q = 1u32 << (BITS - 1);
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if x[i] & q != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    // Gray encode.
    x[1] ^= x[0];
    x[2] ^= x[1];
    let mut t = 0;
    let mut q = 1u32 << (BITS - 1);
    while q > 1 {
        if x[2] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for v in &mut x {
        *v ^= t;
    }
    // Interleave, x most significant.
    (0..BITS).rev().fold(0, |k, b| x.iter().fold(k, |k, v| (k << 1) | u64::from((v >> b) & 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defining property: consecutive cells along the curve are face neighbours.
    #[test]
    fn curve_is_continuous() {
        // Fill a small cube at the origin; its cells are the curve's first (2^k)^3 steps.
        let side = 16u32;
        let mut cells: Vec<(u64, [u32; 3])> = Vec::new();
        for x in 0..side {
            for y in 0..side {
                for z in 0..side {
                    cells.push((key([x, y, z]), [x, y, z]));
                }
            }
        }
        cells.sort_unstable();
        for (i, w) in cells.windows(2).enumerate() {
            assert_eq!(w[0].0, i as u64, "keys must be dense");
            let step: u32 = (0..3).map(|d| w[0].1[d].abs_diff(w[1].1[d])).sum();
            assert_eq!(step, 1, "{:?} -> {:?}", w[0].1, w[1].1);
        }
    }

    #[test]
    fn outliers_leave_the_cells_small() {
        // Bodies on a unit sphere, and another one further and further away.
        let n = 1000;
        let ball = |far: f64| {
            let shell = (1..n).map(|i| {
                let z = 2.0 * f64::from(i) / f64::from(n) - 1.0;
                let (sin, cos) = (2.4 * f64::from(i)).sin_cos();
                (1.0 - z * z).sqrt() * DVec3::new(cos, sin, 0.0) + z * DVec3::Z
            });
            let points: Vec<DVec3> = shell.chain([DVec3::X * far]).collect();
            Grid::new(points.into_iter(), DVec3::splat(0.5))
        };
        let width = |grid: &Grid| {
            let step = DVec3::X * 1e-3;
            2.0 * step.x / (grid.locate(step) - grid.locate(-step)).x
        };
        let cells = f64::from(1u32 << BITS);
        let even = ball(10.0);
        assert_eq!(even.pull, 0.0);
        assert!((width(&even) * cells / ((1.0 + ROOM) * 11.0) - 1.0).abs() < 1e-3);
        for far in [1e3, 1e4, 1e5] {
            let grid = ball(far);
            let limit = COARSEST / f64::from(n).cbrt();
            assert!(width(&grid) < 1.02 * limit, "{} with a body at {far}", width(&grid));
            // Everything keeps its order and stays inside the cube.
            let along = [-1.0, 0.0, 1.0, 2.0, 10.0, 0.5 * far, far];
            let x = along.map(|x| grid.locate(DVec3::X * x).x);
            assert!(x.is_sorted() && x[0] > 0.0 && x[6] < cells, "{x:?}");
        }
        // That holds as long as the main part fits the cube at the finest cells ever wanted.
        let most = f64::from(crate::sort::MAX_BODIES);
        assert!(0.5 * cells * COARSEST / (most.cbrt() * (1.0 + ROOM)) > EVEN);
    }
}
