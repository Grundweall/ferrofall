"""A star, a planet and a disk of test particles, written to planet.npy.

The planet clears its orbit, apart from the bodies that share it 60 degrees ahead and behind.
Lengths are in units of the planet's distance, masses in units of the star's, and G = 1, so the
planet's year lasts 2 pi. Needs NumPy. Then run: ferrofall planet.npy
"""

import numpy as np

PLANET = 3e-3  # three times Jupiter's mass, relative to the Sun's
N = 200_000

rng = np.random.default_rng(1)
radius = np.sqrt(rng.uniform(0.4**2, 2.0**2, N))
angle = rng.uniform(0, 2 * np.pi, N)
speed = radius**-0.5

disk = np.zeros((N, 7))  # x y z vx vy vz mass
disk[:, 0] = radius * np.cos(angle)
disk[:, 1] = radius * np.sin(angle)
disk[:, 2] = rng.normal(0, 0.01, N) * radius
disk[:, 3] = -speed * np.sin(angle)
disk[:, 4] = speed * np.cos(angle)

star = [0, 0, 0, 0, 0, 0, 1]
planet = [1, 0, 0, 0, 1, 0, PLANET]
np.save("planet.npy", np.vstack([star, planet, disk]))
