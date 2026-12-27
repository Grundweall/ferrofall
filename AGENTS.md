# Instructions for agents

Ferrofall is a gravitational N-body simulation that runs on the GPU, written in Rust and WGSL. This file covers
what you need to run it or change it. [README.md](README.md) has the installation steps for each system.

## Running it

Build with `cargo build --release` (Rust 1.95 or later). The program is then `target/release/ferrofall`, and
`--help` lists all options. Debug builds are slow.

`ferrofall` without a command opens a window and does not return until it is closed. These commands need no
display and exit with a code other than 0 if something goes wrong:

```sh
ferrofall render merger -n 64k --skip 200 -o out.png     # picture after 200 steps
ferrofall render merger -n 64k --frames 300 -o out.mp4   # video, needs ffmpeg
ferrofall render bodies.csv --skip 200 -o out.png        # your own bodies
ferrofall bench merger -n 64k                            # speed and force errors as a table
```

- Start with `-n 64k`. The default is one million bodies, the minimum `4k`.
- `ferrofall bench` without arguments takes about three minutes and up to 16 million bodies.
- Scenarios: `merger`, `spiral`, `group`, `shells`, `cosmic`, `collapse`, `plummer`.
- A Vulkan, Metal or DirectX 12 driver is required. In a container without a GPU, Mesa's software driver works
  (`mesa-vulkan-drivers` on Debian, Ubuntu and Fedora). It is slow, so use few bodies.

## Your own bodies

Write a CSV file with the header `x,y,z,vx,vy,vz,mass` or a NumPy array with these columns. Pass the gravitational
constant in the units of the file with `--G`; the default is 1. Files have a fixed number of bodies, so `-n` does
not apply. [docs/own-files.md](docs/own-files.md) has the details, and [examples/](examples) two examples.

## What it cannot do

- Positions and velocities cannot be exported. The output is pictures, videos and the table from `bench`.
- There is only gravity: no gas, collisions or periodic boundaries.
- Close encounters and tight binaries are softened. Do not use it for precise orbits of a few bodies.

## Changing it

Run these before you propose a change. The tests need a GPU or the software driver.

```sh
cargo fmt --check
cargo clippy --release --all-targets --locked -- -D warnings
cargo test --release
```

- [docs/how-it-works.md](docs/how-it-works.md) explains the method and lists which file does what. Read it before
  you change the solver.
- The shaders in `shaders/` are compiled when the program starts, so `cargo build` does not find errors in them.
  The tests cover those of the simulation, but not the ones that draw (`project`, `splat`, `image`, `meter`).
  After a change to these, run `ferrofall render` and look at the picture.
- Some constants and data layouts exist in both Rust and WGSL, such as the tag that `Body::tag` in
  `src/scenario/mod.rs` packs and `shaders/project.wgsl` unpacks. Change both sides.
- The solver has two variants: one for similar masses, used by the built-in scenarios, and one for any masses,
  used for files (`Masses` in `src/solver.rs`, `WEIGHED` in the shaders). Test both.
- After a change to the solver, compare `ferrofall bench merger -n 1M` before and after, with no other program
  using the GPU. Speed and force errors both count.
