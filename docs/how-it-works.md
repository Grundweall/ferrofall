# How it works

Everything happens on the GPU. The CPU makes the initial conditions, then only submits work and
receives a few sums for the panels.

## Tree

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

## When may a node act as a whole?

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
  extra fetch per node. Bodies from a file can have any masses, so there the true ones are used and
  nodes without mass are skipped. The heaviest body of a group then does not count towards *F*, because
  it does not pull itself.
- *s*/*d* must also stay below 0.9. The rule relies on errors with random signs. That assumption fails
  for a group that sees a whole galaxy on one side through expansions that barely converge.

ε describes the worst case of a single interaction, which hardly ever happens, and hundreds of them
mostly cancel: with ε = 0.5 the median error of the total force is 0.1 %. Compared with an opening
angle of 0.8 for the same million bodies and otherwise the same solver, this takes
5 % fewer expansions, 25 % fewer directly summed leaves and 14 % more of the few nodes that act
on single bodies, and leaves a 34 % lower median error (0.095 % instead of 0.14 %).

## Expansions

Nodes carry a mass, a quadrupole and an octupole (the dipole vanishes about the centre of mass).
Groups collect the field of accepted nodes in a local Cartesian expansion up to fourth order in the
potential. Of all combinations of source order *p* and target order *q*, those with *p* + *q* ≤ 5 are
kept, which spends the arithmetic evenly. The expansions include the Plummer softening exactly.

Groups are not large compared with their surroundings everywhere. Nodes much smaller than the group
act on each body separately if they pass the test for that, leaves act by direct summation, and groups
with a far-flung member, whose sphere may contain half the system, are redone body by body.

The lanes of a subgroup walk the tree together, one group each. Siblings are always examined
together, so one bit per level is all the stack there is.

## Time

Leapfrog in kick-drift-kick form with one step for all bodies. The step is fixed as long as that is
good enough. When strong forces would spoil the conservation of energy, as at the peak of a collapse,
it is halved, up to eight times. The criterion is leapfrog's own second-order energy error,

    ΔE = Δt² (W″/12 + Σ m a²/24),

which is measured on the GPU along the way (*W* is the potential energy). The cosmological run
integrates in the scale factor with exact kick and drift factors.

## Initial conditions

- **Galaxies** consist of an exponential disk, a Hernquist halo with eight times its mass and a small
  bulge. Halo and bulge velocities are drawn from distribution functions obtained by Eddington inversion
  in the combined potential of all three components. The disk field is integrated from Bessel modes and
  includes thickness and softening; dispersions follow from Toomre's Q and the epicycle approximation,
  with asymmetric drift. A halo body weighs 6.5 times as much as a disk body.
- **Cosmology** uses the Eisenstein–Hu transfer function without baryon wiggles, normalised to σ₈, and
  second-order Lagrangian perturbation theory for displacements and velocities. At one million bodies,
  each stands for 2.2 × 10¹⁰ solar masses/h.

- **Files** are converted to units in which G, the total mass and the median distance from the centre
  are 1. The GPU works on blocks of 1,024 bodies, so invisible bodies without mass fill up the last one.
  [Your own starting conditions](own-files.md) describes the format.

## Scenarios

- **`merger`**: Two Milky-Way-like galaxies on a parabolic orbit, disks tilted by 20° and −35°, aimed to
  pass at 8.4 kpc. Tidal tails and bridge, then a merger.
- **`spiral`**: One disk with Toomre's Q = 1.2. Swing amplification turns particle noise into spiral arms
  that come and go.
- **`group`**: Five galaxies of different mass fall together.
- **`shells`**: A dwarf galaxy falls straight through a giant elliptical; its stars wrap up into nested
  shells (Hernquist & Quinn 1988).
- **`cosmic`**: The cosmic web in a sphere of 40 Mpc/h radius, from redshift 49 to today: Planck 2018
  cosmology, second-order Lagrangian initial conditions, comoving integration.
- **`collapse`**: A cold, slowly rotating sphere collapses, fragments and undergoes violent relaxation. Tests
  the time step control.
- **`plummer`**: A star cluster in exact equilibrium, used as a test case.

## Picture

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

## Tests

`cargo test --release` takes about 20 seconds and needs a GPU. Among other things it checks

- forces against direct summation in double precision, in five scenarios, and that errors keep falling
  with the tolerance down to 2 × 10⁻⁵, the limit of single precision,
- energy, momentum and angular momentum of a star cluster over 750 steps,
- planets on Kepler orbits, and that a galaxy starts in equilibrium,
- forces between bodies of very different mass, such as a star with a disk or a black hole in a cluster,
- files in all supported formats and units, and three bodies on a figure eight, which must be back at
  their starting points after one period,
- an expanding homogeneous universe, which must stay homogeneous, and an overdense sphere in it, whose
  collapse has an exact solution,
- that runs are reproducible bit by bit however the work is sliced,
- the Hilbert order against a separate implementation on the CPU.

## Where to find what

| | |
|---|---|
| [src/solver.rs](../src/solver.rs), [shaders/tree.wgsl](../shaders/tree.wgsl), [walk](../shaders/walk.wgsl), [far](../shaders/far.wgsl), [near](../shaders/near.wgsl), [stray](../shaders/stray.wgsl) | the gravity solver; the acceptance test is `far_enough` in [shaders/common.wgsl](../shaders/common.wgsl) |
| [src/sort.rs](../src/sort.rs), [src/hilbert.rs](../src/hilbert.rs), [shaders/sort.wgsl](../shaders/sort.wgsl) | ordering along the Hilbert curve |
| [src/sim.rs](../src/sim.rs), [src/clock.rs](../src/clock.rs), [shaders/integrate.wgsl](../shaders/integrate.wgsl) | integration, time step, slicing of the work |
| [src/scenario/](../src/scenario/) | initial conditions |
| [src/monitor.rs](../src/monitor.rs), [src/direct.rs](../src/direct.rs), [shaders/verify.wgsl](../shaders/verify.wgsl) | conservation laws and exact forces |
| [src/render.rs](../src/render.rs), [shaders/project.wgsl](../shaders/project.wgsl), [splat](../shaders/splat.wgsl), [image](../shaders/image.wgsl) | the picture |
| [src/app.rs](../src/app.rs), [src/pace.rs](../src/pace.rs), [src/ui.rs](../src/ui.rs), [src/plot.rs](../src/plot.rs) | window, frame pacing, panels |
| [src/film.rs](../src/film.rs), [src/bench.rs](../src/bench.rs) | the `render` and `bench` commands |

[Back to the README](../README.md)
