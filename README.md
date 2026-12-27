# Ferrofall

[![Rust 1.95+](docs/badges/rust.svg)](https://www.rust-lang.org)
[![GPU: Vulkan, Metal, DirectX 12](docs/badges/gpu.svg)](https://wgpu.rs)
[![License: MIT or Apache 2.0](docs/badges/license.svg)](#license)

**A million bodies under gravity, live on a laptop's integrated graphics. Written in Rust.**

![Two galaxies after their first encounter, one million bodies](docs/merger.jpg)

Ferrofall is a very fast gravity simulator with a real-time 3D view. Watch galaxies collide, a star cluster
hold its balance, or the cosmic web grow out of an almost uniform universe, while you turn, zoom, pause and
change the settings.

Every body attracts every other one, dark matter included, and all of it is computed while you watch.

## Performance

Measured on the integrated GPU of an ordinary laptop chip, an Intel Core Ultra 5 225U:

| Bodies | Time per step | Steps per second |
|---:|---:|---:|
| 65,536 | 4.5 ms | 207 |
| 262,144 | 11 ms | 87 |
| **1,048,576** | **43 ms** | **22** |
| 4,194,304 | 170 ms | 5.7 |
| 16,777,216 | 725 ms | 1.3 |

- **Smooth on screen.** With one million bodies, the window shows 60 frames per second while the simulation
  advances 16 steps per second next to it, on the same GPU.
- **Scales almost perfectly.** From 256 thousand to 16 million bodies, each one costs the same 41 to 43
  nanoseconds per step.
- **Hundreds of times faster than brute force.** Adding up all 1.1 trillion pairs of a million bodies would
  take this GPU about 19 seconds per step instead of 0.043.
- **Fast without cutting corners.** The typical force error is 0.1 %. Ferrofall keeps checking itself against
  the exact forces while it runs and shows you the result.
- **Everything happens on the GPU.** Sorting, tree, forces, motion and picture all stay there; only a few sums
  for the display come back, and nothing waits for them.

`ferrofall bench` measures your own machine in about three minutes. All figures, and how they were taken, are
in [docs/benchmarks.md](docs/benchmarks.md).

## Written in Rust

- **One code base for every GPU.** 7,000 lines of Rust and 1,700 lines of compute shaders, built on
  [wgpu](https://wgpu.rs). No CUDA, no vendor toolkits.
- **One command to build, one file to run.** Cargo fetches and builds everything; the result is a single
  program.
- **Tested against physics.** 38 automatic tests compare it with exact forces in double precision, with Kepler
  orbits and with known solutions of cosmology.

## Install

You need a GPU with a current driver for Vulkan, Metal or DirectX 12, plus
[Git](https://git-scm.com) and [Rust](https://rustup.rs) 1.95 or later. Building takes two to three minutes.

| System | Status |
|---|---|
| Linux | runs; the steps below were tested on Ubuntu 24.04, Fedora 45 and Arch |
| Windows, macOS | the code compiles, but it has not been run there yet |

### 1. Prepare your system

<details open>
<summary><b>Ubuntu, Debian</b></summary>

```sh
sudo apt install build-essential curl git libxkbcommon-x11-0 mesa-vulkan-drivers
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```
</details>

<details>
<summary><b>Fedora</b></summary>

```sh
sudo dnf install gcc curl git libxkbcommon-x11 mesa-vulkan-drivers vulkan-loader
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```
</details>

<details>
<summary><b>Arch Linux</b></summary>

```sh
sudo pacman -Syu --needed base-devel curl git libxkbcommon-x11 vulkan-icd-loader
sudo pacman -S vulkan-radeon      # AMD; for Intel: vulkan-intel, for NVIDIA: nvidia-utils
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```
</details>

<details>
<summary><b>Windows</b></summary>

```powershell
winget install Git.Git
winget install Rustlang.Rustup
```

Rust also needs the Visual Studio C++ Build Tools. If its installer offers to add them, accept; otherwise
follow [these instructions](https://rust-lang.github.io/rustup/installation/windows-msvc.html). Then open a
new terminal.
</details>

<details>
<summary><b>macOS</b></summary>

```sh
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```
</details>

On Linux, the packages above contain the drivers for AMD and Intel GPUs. NVIDIA cards need NVIDIA's own driver.

### 2. Build and install

```sh
git clone https://github.com/Grundweall/ferrofall.git
cd ferrofall
cargo install --locked --path .
```

### 3. Start

```sh
ferrofall
```

**Update:** `git pull`, then `cargo install --locked --path .` again. **Remove:** `cargo uninstall ferrofall`.
To try it without installing, use `cargo run --release` in the project folder.

## First steps

```sh
ferrofall                      # two galaxies collide, one million bodies
ferrofall cosmic -n 512k       # the cosmic web with half a million
ferrofall spiral -n 4M         # one galaxy, four million bodies
ferrofall --help               # everything else
```

Start with `-n 256k` if your GPU is old or small, and go up to `-n 16M` if it is a big one.

![The window with its controls and live measurements](docs/window.jpg)

| Mouse and keys | |
|---|---|
| drag, right drag, wheel | turn, move, zoom |
| `Space`, `.` | pause, single step |
| `R` | restart |
| `1` … `7` | choose a scenario |
| `C`, `D`, `+` `−` | colours, dark matter, brightness |
| `A`, `F` | rotate slowly, reset the view |
| `H`, `F11`, `S` | hide the panels, full screen, save the picture |

The panel on the right shows where the GPU spends its time, how well energy is conserved, and how far the
forces are from their exact values.

## Scenarios

| | |
|---|---|
| <img src="docs/merger.jpg" width="320" alt=""> | **`merger`** Two galaxies like the Milky Way fly past each other, throw out long tails of stars and merge. |
| <img src="docs/spiral.jpg" width="320" alt=""> | **`spiral`** A single disk galaxy grows spiral arms that come and go. |
| <img src="docs/group.jpg" width="320" alt=""> | **`group`** Five galaxies of different sizes fall together. |
| <img src="docs/shells.jpg" width="320" alt=""> | **`shells`** A dwarf galaxy plunges through a giant one, and its stars wrap up into nested shells. |
| <img src="docs/cosmic.jpg" width="320" alt=""> | **`cosmic`** The universe from 50 million years after the Big Bang to today: matter gathers into filaments and clusters. |
| <img src="docs/collapse.jpg" width="320" alt=""> | **`collapse`** A cold cloud collapses under its own weight and bounces back. |
| <img src="docs/plummer.jpg" width="320" alt=""> | **`plummer`** A star cluster in perfect balance. Nothing should happen, and nothing does. |

## Pictures and films

`render` works without opening a window, at any size:

```sh
ferrofall render cosmic --skip 399 --frames 1 -o today.png
ferrofall render merger -n 4M --size 3840x2160 --frames 1500 -o merger.mp4
```

Films need [ffmpeg](https://ffmpeg.org) with the x264 encoder. Fedora's own `ffmpeg-free` lacks it; use the
`ffmpeg` package from [RPM Fusion](https://rpmfusion.org).

## If something goes wrong

| Problem | What to do |
|---|---|
| `found no GPU with a driver for Vulkan, Metal or DirectX 12` | Install or update your graphics driver. On Linux, `vulkaninfo --summary` lists what the system can see. |
| `… lacks required features` | The GPU or its driver is too old: Ferrofall needs subgroup operations. Try a newer driver first. |
| It is slow or stutters | Use fewer bodies (`-n 256k`), close other demanding programs, plug in the laptop. |
| It is extremely slow, and the panel names `llvmpipe` as the GPU | The simulation runs on the processor, because the driver for your graphics card is missing. |
| It stops with many millions of bodies | The GPU has run out of memory. Use a smaller `-n`. |
| `linker … not found` while building | The compiler tools from step 1 are missing. |
| `films need the ffmpeg program` | Install ffmpeg, or write a `.png`. |

If you try it on Windows or macOS, or on an AMD or NVIDIA card, an
[issue](https://github.com/Grundweall/ferrofall/issues) saying how it went is very welcome.

## Learn more

- [How it works](docs/how-it-works.md): the method, its limits, the tests, and a map of the code
- [Speed and accuracy](docs/benchmarks.md): all measurements

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in this work,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or
conditions.
