# Your own starting conditions

Ferrofall can load bodies from a text file or a NumPy array:

```sh
ferrofall my-bodies.csv
ferrofall snapshot.npy --G 43009
ferrofall render snapshot.npy -o film.mp4
```

In the window, the file is the first entry of the scenario list. `R` reads it again and starts over, so you can
edit it while the program runs. `0` returns to it from a built-in scenario.

## Format

One line or row per body, 2 to 16,777,216 bodies.

**Text** (`.csv`, `.txt` or any other name): numbers separated by commas, semicolons or spaces, with a point as
the decimal mark. Lines starting with `#` are comments. The first line may name the columns:

```
x,y,z,vx,vy,vz,mass
0,0,0,0,0,0,1
1,0,0,0,1,0,0.001
```

| Column | Meaning | If missing |
|---|---|---|
| `x`, `y`, `z` | position | required |
| `vx`, `vy`, `vz` | velocity | 0 |
| `mass` or `m` | mass, which may be 0 | all bodies share a total mass of 1 equally |
| `group` | 0 to 7, for the colour | coloured by distance from the centre |
| `dark` | 1 for dark matter, which is hidden until you press `D` | 0 |

Named columns can be in any order, and unknown ones are ignored. Without names, the columns must be in the order
of this table; the first 3, 6, 7, 8 or 9 of them may be given.

**NumPy** (`.npy`): an array of shape `(bodies, columns)` of type `float32` or `float64`, with the columns in
the order of the table.

```python
import numpy as np
np.save("my-bodies.npy", np.column_stack([positions, velocities, masses]))
```

## Units

Any consistent units work. `--G` is the gravitational constant in them:

| Length, mass, velocity | `--G` | Unit of time |
|---|---:|---|
| units with G = 1 | 1 (default) | |
| m, kg, m/s | 6.6743e-11 | 1 s |
| au, solar masses, au/year | 39.478 | 1 year |
| pc, solar masses, km/s | 4.3009e-3 | 0.978 million years |
| kpc, 10¹⁰ solar masses, km/s | 43009 | 0.978 billion years |

Times and lengths in the window are in the units of the file. The centre of mass is moved to the origin and
brought to rest.

## Softening and time step

Gravity is weakened below the softening length (Plummer softening). `--softening` sets it in the units of the
file. Without it,

- up to 100 bodies get 1 % of the smallest distance between two of them,
- larger numbers get 0.6 times the typical distance between neighbours, which suits systems where each body
  stands for many, such as galaxies.

Set it yourself if single bodies matter in a large system, for example a massive black hole in a star cluster.

The time step follows from the shortest orbital periods at the start. It is shortened during the run if the
conservation of energy requires it, and `--dt 0.5` halves it. The right panel shows the energy error.

## Display

Up to 100 bodies are drawn as dots, each in its own colour unless there are groups. In larger systems this
applies to bodies with more than 100 times the median mass, such as a star with planets. All other bodies are
equally bright, whatever their mass.

## Examples

- [examples/figure-eight.csv](../examples/figure-eight.csv): three bodies on a common orbit in the shape of an
  eight. Run `ferrofall examples/figure-eight.csv`.
- [examples/planet.py](../examples/planet.py): a planet in a disk of 200,000 massless bodies. It clears a gap,
  and some bodies stay on its orbit, 60° ahead and behind. Run `python3 examples/planet.py`, then
  `ferrofall planet.npy`.

A snapshot from Gadget, AREPO or SWIFT in HDF5 format can be converted with [h5py](https://www.h5py.org):

```python
import h5py
import numpy as np

rows = []
with h5py.File("snapshot.hdf5") as f:
    for kind in range(6):  # gas, halo, disk, bulge, stars, black holes
        if f"PartType{kind}" not in f:
            continue
        part = f[f"PartType{kind}"]
        n = len(part["Coordinates"])
        mass = part["Masses"][:] if "Masses" in part else np.full(n, f["Header"].attrs["MassTable"][kind])
        group, dark = np.full(n, kind), np.full(n, kind == 1)
        rows.append(np.column_stack([part["Coordinates"], part["Velocities"], mass, group, dark]))
np.save("snapshot.npy", np.vstack(rows))
```

With Gadget's usual units (kpc, 10¹⁰ solar masses, km/s), load the result with `--G 43009`. This works for
snapshots without cosmological expansion. Gas is treated like stars.

## Limits

- The only force is gravity, in empty space without expansion or periodic boundaries.
- All bodies share one time step, and the GPU computes in single precision. Close encounters and tight binaries
  are therefore not followed accurately. For precise orbits of a few bodies, use a dedicated integrator such as
  [REBOUND](https://rebound.readthedocs.io).
- Forces have a median error of about 0.1 % with many bodies. `--tolerance` changes that. Up to 100 bodies are
  computed to single precision.

[Back to the README](../README.md)
