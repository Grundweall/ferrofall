# nbodysim

A gravitational N-body simulation that runs and draws a million bodies in real time on a laptop's
integrated GPU. Every body attracts every other one, dark matter included; there are no test
particles, no grid and no cutoff. The window shows, next to the picture, how well energy and
momentum are conserved and how far the forces are from direct summation *right now*.

![Two disk galaxies after their first encounter, one million bodies](docs/merger.jpg)

*Two disk galaxies with live dark haloes after their first encounter. One million bodies, drawn by
this program.*

| One million bodies, two colliding galaxies | |
|---|---|
| Force calculation, sorting and integration | 43 ms per step (Intel Arrow Lake iGPU, 64 execution units) |
| In the window, 1600 × 1000 pixels | 60 frames and 16 steps per second |
| Force error against direct summation | median 0.1 %, 99 % of bodies below 0.5 to 0.9 % depending on the stage of the encounter |
| Energy error over 500 steps (260 million years) | 5.3 × 10⁻⁴ |
| Direct summation at the rate this GPU reaches | about 19 s per step |

[Speed and accuracy](#speed-and-accuracy) explains how these were measured.

## Run it

```sh
cargo run --release                          # two galaxies collide, one million bodies
cargo run --release -- cosmic -n 512k        # the cosmic web with half a million
cargo run --release -- --help                # everything else
```

This needs Rust 1.95 or later and a GPU with a driver for Vulkan, Metal or DirectX 12 that supports
subgroup operations. On an older or smaller GPU, start with `-n 256k`.

| Input | Effect |
|---|---|
| drag, right drag, wheel | orbit, move, zoom |
| `Space`, `.` | pause, single step |
| `R` | restart |
| `1` … `7` | choose a scenario |
| `C`, `D`, `+` `−` | colours, dark matter, exposure |
| `A`, `F` | rotate slowly, reset the view |
| `H`, `F11`, `S` | hide the panels, full screen, save the picture |

Films and stills can be made without a window (films need `ffmpeg`):

```sh
nbodysim render merger -n 4M --size 3840x2160 --frames 1500 -o merger.mp4
nbodysim render cosmic --skip 399 --frames 1 -o today.png
```

![The window with its panels](docs/window.jpg)

The panel on the right splits the GPU time by stage, plots the energy error, and keeps comparing the
forces on a random sample of bodies with their exact values. Those come from direct summation over all
bodies, done on the GPU while the simulation goes on.

## Scenarios

| | |
|---|---|
| ![](docs/merger.jpg) | **`merger`** Two Milky-Way-like galaxies on a parabolic orbit, disks tilted by 20° and −35°, aimed to pass at 8.4 kpc. Tidal tails and bridge, then a merger. |
| ![](docs/spiral.jpg) | **`spiral`** One disk with Toomre's Q = 1.2. Swing amplification turns particle noise into spiral arms that come and go. |
| ![](docs/group.jpg) | **`group`** Five galaxies of different mass fall together. |
| ![](docs/shells.jpg) | **`shells`** A dwarf galaxy falls straight through a giant elliptical; its stars wrap up into nested shells (Hernquist & Quinn 1988). |
| ![](docs/cosmic.jpg) | **`cosmic`** The cosmic web in a sphere of 40 Mpc/h radius, from redshift 49 to today: Planck 2018 cosmology, second-order Lagrangian initial conditions, comoving integration. |
| ![](docs/collapse.jpg) | **`collapse`** A cold, slowly rotating sphere collapses, fragments and relaxes violently. A torture test for the time step. |
| ![](docs/plummer.jpg) | **`plummer`** A star cluster in exact equilibrium. Nothing should happen, and nothing does. |

## Speed and accuracy

Measured on an Intel Core Ultra 5 225U (Arrow Lake, integrated GPU with 64 execution units at 2.0 GHz) with
15 GB of memory under Fedora 45 with Mesa 26.3.2, on mains power and with an otherwise idle desktop. Each row is
the middle one of three runs, whose step times differed by less than 1 % in 16 of the 19 rows and by 2.1 %
at most. CPU and GPU of a laptop share one power budget: with three CPU-heavy programs next to it, the GPU
fell to 350 MHz and the window from 16 steps per second to between 1 and 7. With all cores busy, the picture
stuttered as well.

`cargo run --release -- bench` prints the first three tables for the machine at hand in about three
minutes. Times are GPU milliseconds per complete step from timestamp queries, averaged over at least 3.5
seconds after a warm-up. Errors are |a − a_exact| / |a_exact| over eight random samples of 512 bodies, where
the exact forces are sums over all bodies.

| Bodies (`merger`) | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 0.55 | 0.16 | 2.22 | 0.55 | 0.79 | 0.23 | 4.51 | 206.6 | 0.15 % | 2.1 % |
| 262,144 | 1.84 | 0.70 | 2.91 | 2.66 | 2.31 | 0.61 | 11.03 | 86.8 | 0.15 % | 1.4 % |
| 1,048,576 | 6.30 | 2.67 | 12.02 | 12.07 | 8.30 | 1.83 | 43.20 | 22.5 | 0.10 % | 0.59 % |
| 4,194,304 | 23.91 | 10.91 | 46.73 | 49.86 | 31.26 | 7.49 | 170.16 | 5.7 | 0.098 % | 0.44 % |
| 8,388,608 | 48.05 | 23.58 | 93.52 | 104.13 | 62.25 | 15.50 | 347.01 | 2.8 | 0.094 % | 0.42 % |
| 16,777,216 | 108.88 | 53.42 | 180.44 | 215.42 | 122.09 | 45.02 | 725.27 | 1.3 | 0.093 % | 0.37 % |

| Tolerance (`merger`, 1M) | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6.38 | 2.64 | 10.46 | 10.71 | 7.46 | 1.76 | 39.40 | 24.7 | 0.15 % | 0.81 % |
| 0.5 | 6.33 | 2.63 | 12.01 | 12.07 | 8.29 | 1.83 | 43.16 | 22.5 | 0.10 % | 0.59 % |
| 0.1 | 6.33 | 2.63 | 16.33 | 14.96 | 11.25 | 1.81 | 53.31 | 18.3 | 0.058 % | 0.41 % |
| 0.02 | 6.34 | 2.67 | 24.70 | 19.91 | 17.48 | 1.92 | 73.02 | 13.4 | 0.029 % | 0.19 % |
| 0.004 | 6.31 | 2.63 | 50.65 | 28.33 | 30.37 | 1.97 | 120.26 | 8.1 | 0.014 % | 0.097 % |
| 0.001 | 6.35 | 2.64 | 90.21 | 39.96 | 52.36 | 2.10 | 193.62 | 5.1 | 0.0069 % | 0.052 % |

| Scenario, 1M bodies | sort | tree | walk | far | near | other | step | steps/s | median | 99 % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Galaxy merger | 6.32 | 2.63 | 12.03 | 12.10 | 8.34 | 1.84 | 43.27 | 22.5 | 0.10 % | 0.59 % |
| Disk galaxy | 6.30 | 2.63 | 13.01 | 13.10 | 8.43 | 1.84 | 45.31 | 21.4 | 0.12 % | 0.53 % |
| Compact group | 6.30 | 2.63 | 12.65 | 11.81 | 8.60 | 1.82 | 43.83 | 22.2 | 0.12 % | 0.81 % |
| Shell galaxy | 6.35 | 2.64 | 9.79 | 12.63 | 7.61 | 1.82 | 40.83 | 23.8 | 0.14 % | 1.4 % |
| Cosmic web | 6.22 | 2.64 | 36.13 | 15.50 | 14.30 | 2.34 | 77.14 | 12.7 | 0.051 % | 0.36 % |
| Cold collapse | 6.16 | 2.63 | 14.80 | 8.99 | 7.33 | 1.97 | 41.89 | 23.1 | 0.23 % | 1.4 % |
| Plummer sphere | 6.34 | 2.64 | 9.43 | 12.78 | 7.32 | 1.83 | 40.33 | 24.1 | 0.064 % | 0.57 % |

Largest energy error |ΔE / E₀| at any time during a run. For the comoving run it is the violation of
the Layzer–Irvine equation.

| Scenario | Bodies | Steps | Largest energy error |
|:---|---:|---:|---:|
| `merger` | 1,048,576 | 504 | 5.3 × 10⁻⁴ |
| `cosmic` | 131,072 | 400 | 3.2 × 10⁻⁴ |
| `collapse` | 262,144 | 692 | 5.7 × 10⁻³ |
| `plummer` | 262,144 | 1,004 | 1.0 × 10⁻⁴ |
| `spiral` | 262,144 | 1,500 | 3.4 × 10⁻⁴ |
| `shells` | 262,144 | 1,500 | 2.5 × 10⁻⁴ |
| `group` | 262,144 | 2,000 | 4.3 × 10⁻⁴ |
| `merger` | 262,144 | 2,804 | 8.5 × 10⁻⁴ |

## How it works

Everything happens on the GPU. The CPU makes the initial conditions, then only submits work and
receives a few sums for the panels.

### Tree

Each step sorts the bodies along a Hilbert curve (39-bit keys, five radix passes) and lays a perfectly
balanced binary tree over the sorted array. Node *h* has the children 2*h* and 2*h* + 1, so the tree
needs no pointers and no construction beyond the upward pass that computes centres of mass, moments
and exact bounding radii. A leaf holds 4 bodies. Forces are computed for groups of 32 neighbours.

The curve is shifted by a random offset every step. Force errors then change from step to step instead
of pushing the same way for a long time. Keeping the order for several steps would save a sixth of the
time, but the energy then drifted by 5 × 10⁻⁵ per time unit instead of less than 10⁻⁶.

Bodies flung far out would normally stretch the cube around the curve and waste its resolution. The
space outside the bulk of the bodies is therefore compressed. In a cold collapse with ejecta this
keeps a step at 12–14 ms where it used to climb from 11 to 39 ms.

### When may a node act as a whole?

Tree codes usually accept a node if it looks smaller than some opening angle θ. That computes the pull
of a hundred stars with the same relative accuracy as that of an eighth of the galaxy, although an error
in the latter matters far more. Here every interaction may contribute the same *absolute* error instead,
which is the cheapest way to a given accuracy of the sum.

Let a node of mass *M* and a target group have a distance *d* between their centres, and let *s* be the
sum of their radii. Expansions cut off after the third order leave out terms of relative size
(*s*/*d*)⁴ and higher. Where the two spheres come closest, they add up to

    ΔF ≈ G M (s/d)⁴ / (d − s)²

apart from a factor between 1 and 5 that can be left to the tolerance. The node is accepted if
ΔF < ε *F*, where *F* is the local pull and ε the tolerance (`--tolerance`). Three details make this
cheap and robust:

- *F* is not the force on the bodies, which vanishes in the middle of a galaxy without anything there
  needing infinite precision. It is the strongest pull that any node around the group exerts at its own
  edge, max *GM*/*r*², found by climbing the tree once per group.
- *M* needs no memory access. In a balanced tree all nodes of a level hold the same number of bodies.
  Taking the true masses instead gave about 10 % lower median errors for the same work, but costs an
  extra fetch per node.
- *s*/*d* must also stay below 0.9. The rule relies on errors with random signs. That assumption fails
  for a group that sees a whole galaxy on one side through expansions that barely converge.

ε describes the worst case of a single interaction, which hardly ever happens, and hundreds of them
mostly cancel: with ε = 0.5 the median error of the total force is 0.1 %. Compared with an opening
angle of 0.8 for the same million bodies and otherwise the same solver, this takes
5 % fewer expansions, 25 % fewer directly summed leaves and 14 % more of the few nodes that act
on single bodies, and leaves a 34 % lower median error (0.095 % instead of 0.14 %).

### Expansions

Nodes carry a mass, a quadrupole and an octupole (the dipole vanishes about the centre of mass).
Groups collect the field of accepted nodes in a local Cartesian expansion up to fourth order in the
potential. Of all combinations of source order *p* and target order *q*, those with *p* + *q* ≤ 5 are
kept, which spends the arithmetic evenly. The expansions include the Plummer softening exactly.

Groups are not large compared with their surroundings everywhere. Nodes much smaller than the group
act on each body separately if they pass the test for that, leaves act by direct summation, and groups
with a far-flung member, whose sphere may contain half the system, are redone body by body.

The lanes of a subgroup walk the tree together, one group each. Siblings are always examined
together, so one bit per level is all the stack there is.

### Time

Leapfrog in kick-drift-kick form with one step for all bodies. The step is fixed as long as that is
good enough. When strong forces would spoil the conservation of energy, as at the peak of a collapse,
it is halved, up to eight times. The criterion is leapfrog's own second-order energy error,

    ΔE = Δt² (W″/12 + Σ m a²/24),

which is measured on the GPU along the way (*W* is the potential energy). The cosmological run
integrates in the scale factor with exact kick and drift factors.

### Initial conditions

- **Galaxies** consist of an exponential disk, a Hernquist halo with eight times its mass and a small
  bulge. Halo and bulge velocities are drawn from distribution functions obtained by Eddington inversion
  in the combined potential of all three components. The disk field is integrated from Bessel modes and
  includes thickness and softening; dispersions follow from Toomre's Q and the epicycle approximation,
  with asymmetric drift. A halo body weighs 6.5 times as much as a disk body.
- **Cosmology** uses the Eisenstein–Hu transfer function without baryon wiggles, normalised to σ₈, and
  second-order Lagrangian perturbation theory for displacements and velocities. At one million bodies,
  each stands for 2.2 × 10¹⁰ solar masses/h.

### Picture

Each body becomes a normalised kernel whose size follows the distance to its neighbours. Splats go into
a pyramid of resolutions according to their size, so that no body covers more than a small patch of
pixels. Light is added up in 32-bit floating point, bloomed, metered and compressed with an asinh curve
that preserves hue. Colours show the ages and temperatures of stars, the galaxy of origin, speed or
density.

Simulation and display share one GPU without disturbing each other. A step is a list of small slices,
and each frame runs as many as fit between two refreshes of the display. Since leapfrog trajectories are
straight between kicks, bodies are drawn at the integrator's own position for that very moment, not
interpolated from old states. In three runs of 34 seconds with one million bodies on an otherwise idle
machine, the merger delivered one picture per refresh of the 60 Hz display once the first second was over.
The only irregularity is the comparison with direct summation every four seconds, which starts one picture
8 to 10 ms late; the next one makes up for it.

## Tests

`cargo test --release` takes about 20 seconds and needs a GPU. Among other things it checks

- forces against direct summation in double precision, in five scenarios, and that errors keep falling
  with the tolerance down to 2 × 10⁻⁵, the limit of single precision,
- energy, momentum and angular momentum of a star cluster over 750 steps,
- planets on Kepler orbits, and that a galaxy starts in equilibrium,
- an expanding homogeneous universe, which must stay homogeneous, and an overdense sphere in it, whose
  collapse has an exact solution,
- that runs are reproducible bit by bit however the work is sliced,
- the Hilbert order against a separate implementation on the CPU.

## Limits

- All bodies share one time step. Tight binaries and the innermost cusp of a halo are softened, not
  resolved; this is a code for collisionless systems.
- The GPU computes in single precision, so forces cannot get better than about 10⁻⁵.
- The cosmological sphere is isolated. Tides from outside are missing, so its outer parts are not
  representative.
- Halo bodies are heavier than disk bodies and slowly heat the disk. The bulge changes its size by about
  5 % while it settles, because its velocities assume a spherical potential.
- It has only run on one GPU so far, an Intel Arrow Lake iGPU under Linux, and on Mesa's software
  renderer. Metal and DirectX 12 are untested.

## Code

| | |
|---|---|
| [src/solver.rs](src/solver.rs), [shaders/tree.wgsl](shaders/tree.wgsl), [walk](shaders/walk.wgsl), [far](shaders/far.wgsl), [near](shaders/near.wgsl), [stray](shaders/stray.wgsl) | the gravity solver; the acceptance test is `far_enough` in [shaders/common.wgsl](shaders/common.wgsl) |
| [src/sort.rs](src/sort.rs), [src/hilbert.rs](src/hilbert.rs), [shaders/sort.wgsl](shaders/sort.wgsl) | ordering along the Hilbert curve |
| [src/sim.rs](src/sim.rs), [src/clock.rs](src/clock.rs), [shaders/integrate.wgsl](shaders/integrate.wgsl) | integration, time step, slicing of the work |
| [src/scenario/](src/scenario/) | initial conditions |
| [src/monitor.rs](src/monitor.rs), [src/direct.rs](src/direct.rs), [shaders/verify.wgsl](shaders/verify.wgsl) | conservation laws and exact forces |
| [src/render.rs](src/render.rs), [shaders/project.wgsl](shaders/project.wgsl), [splat](shaders/splat.wgsl), [image](shaders/image.wgsl) | the picture |
| [src/app.rs](src/app.rs), [src/pace.rs](src/pace.rs), [src/ui.rs](src/ui.rs), [src/plot.rs](src/plot.rs) | window, frame pacing, panels |
| [src/film.rs](src/film.rs), [src/bench.rs](src/bench.rs) | the `render` and `bench` commands |

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in this work,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or
conditions.
