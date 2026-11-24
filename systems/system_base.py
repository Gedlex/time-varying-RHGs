from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from numpy import ndarray

if TYPE_CHECKING:
    from casadi import MX
    from cvxpy import Expression

type Vector = ndarray | Expression | MX


class SystemBase(ABC):
    """Interface for the discrete-time systems used by the controllers.

    States and inputs are numeric arrays in simulation and cvxpy or casadi expressions
    inside the controllers, so implementations of f and h must support all three.

    Attributes:
        n: State dimension.
        m: Input dimension.
        p: Output dimension.
        dt: Sampling time.
    """

    n: int
    m: int
    p: int
    dt: float

    def step(self, x: Vector, u: Vector, t: int = 0, w: Vector | None = None) -> Vector:
        """Advances the system by one time step.

        Args:
            x: Current state.
            u: Current input.
            t: Time step.
            w: Process noise added to the next state, if given.

        Returns:
            The next state.
        """
        x_next = self.f(x, u, t)
        return x_next if w is None else x_next + w

    def get_output(
        self, x: Vector, u: Vector, t: int = 0, v: Vector | None = None
    ) -> Vector:
        """Evaluates the measured output.

        Args:
            x: Current state.
            u: Current input.
            t: Time step.
            v: Measurement noise added to the output, if given.

        Returns:
            The measured output.
        """
        y = self.h(x, u, t)
        return y if v is None else y + v

    @abstractmethod
    def f(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        """Computes the nominal next state.

        Args:
            x: Current state.
            u: Current input.
            t: Time step.

        Returns:
            The next state without process noise.
        """
        ...

    @abstractmethod
    def h(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        """Computes the nominal output.

        Args:
            x: Current state.
            u: Current input.
            t: Time step.

        Returns:
            The output without measurement noise.
        """
        ...
