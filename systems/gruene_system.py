from __future__ import annotations

from typing import cast

import numpy as np
from numpy import ndarray
from numpy.random import SeedSequence

from .system_base import SystemBase, Vector


class GrueneSystem(SystemBase):
    """Scalar example system of Grüne and Pirkelmann with a time-varying disturbance.

    The next state is the sum of the current state, the input, and a disturbance. The
    disturbance is a sinusoid with amplitude 2 and a period of 24 steps plus uniform
    noise in [-0.25, 0.25]. The output is the full state.

    Attributes:
        seed: Seed of the random part of the disturbance.
    """

    n = 1
    m = 1
    p = 1
    dt = 1
    seed: int

    def __init__(self, seed: int | None = None) -> None:
        """Initializes the system.

        Args:
            seed: Seed of the random part of the disturbance. None requests a randomly
                generated seed, which is stored in `seed` so that runs can be reproduced.
        """
        self.seed = seed if seed is not None else cast(int, SeedSequence().entropy)

    def f(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        return x + u + self.w(t)

    def h(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        return x

    def w(self, t: int) -> ndarray:
        """Computes the disturbance of a time step.

        The random part is drawn from a generator seeded with `seed` and t, so it is the
        same on every call for a given t.

        Args:
            t: Time step.

        Returns:
            The disturbance as an array of shape (1,).
        """
        rng = np.random.default_rng(SeedSequence(self.seed, spawn_key=(t,)))
        return -2 * np.sin(t * np.pi / 12) + (0.5 * rng.random(1) - 0.25)
