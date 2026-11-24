from __future__ import annotations

import numpy as np
from numpy import ndarray

from .system_base import SystemBase, Vector


class LinearSystem(SystemBase):
    """Linear system whose matrices repeat with period T.

    The dynamics are given by a state matrix A, an input matrix B, and a state offset d,
    the output by an output matrix C and a feedthrough matrix D. Time-invariant systems
    are the special case T = 1.

    Attributes:
        T: Period length.
        A: State matrices of shape (T, n, n).
        B: Input matrices of shape (T, n, m).
        C: Output matrices of shape (T, p, n).
        D: Feedthrough matrices of shape (T, p, m).
        d: State offsets of shape (T, n, 1).
    """

    T: int
    A: ndarray
    B: ndarray
    C: ndarray
    D: ndarray
    d: ndarray

    def __init__(
        self,
        A: ndarray,
        B: ndarray,
        C: ndarray,
        D: ndarray,
        d: ndarray | None = None,
        dt: float = 1,
    ) -> None:
        """Initializes the system.

        The period T is taken from the leading dimension of A; pass matrices without it
        for a time-invariant system.

        Args:
            A: State matrix of shape (n, n) or (T, n, n).
            B: Input matrix of shape (n, m) or (T, n, m).
            C: Output matrix of shape (p, n) or (T, p, n).
            D: Feedthrough matrix of shape (p, m) or (T, p, m).
            d: State offset of shape (n,) or (T, n). Defaults to zero.
            dt: Sampling time.
        """
        self.T = A.shape[0] if A.ndim > 2 else 1
        self.n, self.m, self.p = *B.shape[-2:], C.shape[-2]
        self.dt = dt

        self.A = A.reshape(self.T, self.n, self.n)
        self.B = B.reshape(self.T, self.n, self.m)
        self.C = C.reshape(self.T, self.p, self.n)
        self.D = D.reshape(self.T, self.p, self.m)
        self.d = (np.zeros((self.T, self.n)) if d is None else d).reshape(
            self.T, self.n, 1
        )

    def f(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        idx = t % self.T
        return (
            self.A[idx] @ x.reshape((self.n, 1))
            + self.B[idx] @ u.reshape((self.m, 1))
            + self.d[idx]
        )

    def h(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        idx = t % self.T
        return self.C[idx] @ x.reshape((self.n, 1)) + self.D[idx] @ u.reshape(
            (self.m, 1)
        )

    def f_grad(self, t: int = 0) -> tuple[ndarray, ndarray]:
        """Computes the transposed Jacobians of the dynamics.

        Args:
            t: Time step.

        Returns:
            The transposed state and input matrices of time step t.
        """
        idx = t % self.T
        return self.A[idx].T, self.B[idx].T
