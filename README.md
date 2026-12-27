# Ferrofall

[![Rust 1.95+](docs/badges/rust.svg)](https://www.rust-lang.org)
[![GPU: Vulkan, Metal, DirectX 12](docs/badges/gpu.svg)](https://wgpu.rs)
[![License: MIT or Apache 2.0](docs/badges/license.svg)](#license)

Ferrofall is a real-time gravitational N-body simulation written in Rust. It runs on the GPU and handles one
million bodies interactively on a laptop's integrated graphics.

![Two galaxies after their first encounter, one million bodies](docs/merger.jpg)

- Tree code with fast multipole expansions, implemented in compute shaders
- 60 frames and 16 simulation steps per second with one million bodies on an Intel Core Ultra 5 225U
- Up to 16 million bodies
- Seven scenarios, including galaxy mergers and cosmological structure formation
- Loads your own starting conditions from CSV and NumPy files
- Force and energy errors measured and displayed while the simulation runs
- Export of pictures and videos

## Performance

Measured on the integrated GPU of an Intel Core Ultra 5 225U with the `merger` scenario:

| Bodies | Time per step | Steps per second |
|---:|---:|---:|
| 65,536 | 4.5 ms | 207 |
| 262,144 | 11 ms | 87 |
| 1,048,576 | 43 ms | 22 |
| 4,194,304 | 170 ms | 5.7 |
| 16,777,216 | 725 ms | 1.3 |

These are rates without a window. From 256 thousand to 16 million bodies, the cost is 41 to 43 ns per body and
step. At one million bodies the median force error is 0.1 %. Direct summation over all pairs would take about
19 s per step on the same GPU.

`ferrofall bench` runs the benchmark on your machine in about three minutes. The full results and the
measurement conditions are in [docs/benchmarks.md](docs/benchmarks.md).

## Rust implementation

The program consists of 7,500 lines of Rust and 1,700 lines of WGSL compute shaders. It uses
[wgpu](https://wgpu.rs), so the same code targets Vulkan, Metal and DirectX 12 and needs neither CUDA nor a
vendor SDK. Sorting, tree construction, force calculation, integration and rendering all run on the GPU.

46 tests compare the forces with direct summation in double precision and check energy conservation, Kepler
orbits and analytic cosmological solutions, among other things.

## Installation

Requirements: a GPU with a current driver for Vulkan, Metal or DirectX 12, [Git](https://git-scm.com), and
[Rust](https://rustup.rs) 1.95 or later. Building takes two to three minutes.

| System | Status |
|---|---|
| Linux | works; steps tested on Ubuntu 24.04, Fedora 45 and Arch |
| Windows, macOS | compiles, not yet run |

### 1. Install the dependencies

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

### 3. Run

```sh
ferrofall
```

To run it without installing, use `cargo run --release` in the project folder. To update, run `git pull` and
repeat the install command. To remove it, run `cargo uninstall ferrofall`.

## Usage

```sh
ferrofall                      # two galaxies collide, one million bodies
ferrofall cosmic -n 512k       # the cosmic web with half a million
ferrofall spiral -n 4M         # one galaxy, four million bodies
ferrofall my-bodies.csv        # your own starting conditions
ferrofall --help               # all options
```

The default is one million bodies. On slower GPUs, start with `-n 256k`. The maximum is `-n 16M`.

![The window with its controls and live measurements](docs/window.jpg)

| Mouse and keys | |
|---|---|
| drag, right drag, wheel | turn, move, zoom |
| `Space`, `.` | pause, single step |
| `R` | restart |
| `1` … `7`, `0` | choose a scenario, return to your own file |
| `C`, `D`, `+` `−` | colours, dark matter, brightness |
| `A`, `F` | rotate slowly, reset the view |
| `H`, `F11`, `S` | hide the panels, full screen, save the picture |

The right panel shows GPU time by stage, energy and momentum conservation, and the force error relative to
direct summation.

## Scenarios

| | |
|---|---|
| <img src="docs/merger.jpg" width="320" alt=""> | **`merger`** Two galaxies similar to the Milky Way collide and merge. |
| <img src="docs/spiral.jpg" width="320" alt=""> | **`spiral`** A disk galaxy develops spiral arms. |
| <img src="docs/group.jpg" width="320" alt=""> | **`group`** Five galaxies of different mass merge. |
| <img src="docs/shells.jpg" width="320" alt=""> | **`shells`** A dwarf galaxy falls through a giant elliptical galaxy. Its stars form shells. |
| <img src="docs/cosmic.jpg" width="320" alt=""> | **`cosmic`** Structure formation from redshift 49, about 50 million years after the Big Bang, to today. |
| <img src="docs/collapse.jpg" width="320" alt=""> | **`collapse`** A cold, slowly rotating sphere collapses. |
| <img src="docs/plummer.jpg" width="320" alt=""> | **`plummer`** A star cluster in equilibrium, used as a test case. |

## Your own starting conditions

Ferrofall loads bodies from a text file or a NumPy array with the columns `x y z vx vy vz mass`:

```sh
ferrofall examples/figure-eight.csv     # three bodies
python3 examples/planet.py              # needs NumPy; writes planet.npy
ferrofall planet.npy
```

![A planet opens a gap in a disk of 200,000 bodies](docs/planet.jpg)

The masses may differ by any factor and may be zero. Any units work if you give the gravitational constant in
them, for example `--G 6.6743e-11` for metres, kilograms and seconds.

[Your own starting conditions](docs/own-files.md) describes the format, units and settings, and how to convert
snapshots from Gadget, AREPO and SWIFT.

## Pictures and videos

`render` writes pictures and videos without opening a window:

```sh
ferrofall render cosmic --skip 399 --frames 1 -o today.png
ferrofall render merger -n 4M --size 3840x2160 --frames 1500 -o merger.mp4
```

Videos need [ffmpeg](https://ffmpeg.org) with the x264 encoder. Fedora's `ffmpeg-free` package does not include
it; use `ffmpeg` from [RPM Fusion](https://rpmfusion.org).

## Troubleshooting

| Problem | Solution |
|---|---|
| `found no GPU with a driver for Vulkan, Metal or DirectX 12` | Install or update the graphics driver. On Linux, `vulkaninfo --summary` lists the detected GPUs. |
| `… lacks required features` | The GPU or driver does not support subgroup operations. Try a newer driver. |
| Low frame or step rate | Use fewer bodies (`-n 256k`), close other demanding programs, connect the laptop to power. |
| Very slow, and the panel shows `llvmpipe` as the GPU | The simulation is running on the CPU. Install the driver for your graphics card. |
| Crash with many millions of bodies | The GPU is probably out of memory. Use a smaller `-n`. |
| `linker … not found` while building | Install the compiler tools from step 1. |
| `films need the ffmpeg program` | Install ffmpeg, or write a `.png` instead. |

Reports from Windows, macOS, AMD and NVIDIA systems are welcome in the
[issues](https://github.com/Grundweall/ferrofall/issues).

## Documentation

- [Your own starting conditions](docs/own-files.md): file format, units, examples
- [How it works](docs/how-it-works.md): method, limits, tests, code overview
- [Speed and accuracy](docs/benchmarks.md): benchmark results
- [Instructions for agents](AGENTS.md): for AI agents that use or change the program

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in this work,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or
conditions.
