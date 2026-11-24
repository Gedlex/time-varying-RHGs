from __future__ import annotations

import cvxpy as cp
import numpy as np
from numpy import ndarray

from .system_base import SystemBase, Vector


class LinearSystem(SystemBase):
    """Linear system whose matrices repeat with period `period`.

    The dynamics are given by a state matrix A, an input matrix B, and a state offset d,
    the output by an output matrix C and a feedthrough matrix D. Time-invariant systems
    are the special case `period` = 1.

    Attributes:
        period: Period length.
        A: State matrices of shape (period, n, n).
        B: Input matrices of shape (period, n, m).
        C: Output matrices of shape (period, p, n).
        D: Feedthrough matrices of shape (period, p, m).
        d: State offsets of shape (period, n, 1).
    """

    period: int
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
        self.period = A.shape[0] if A.ndim > 2 else 1
        self.n, self.m, self.p = *B.shape[-2:], C.shape[-2]
        self.dt = dt

        self.A = A.reshape(self.period, self.n, self.n)
        self.B = B.reshape(self.period, self.n, self.m)
        self.C = C.reshape(self.period, self.p, self.n)
        self.D = D.reshape(self.period, self.p, self.m)
        self.d = (np.zeros((self.period, self.n)) if d is None else d).reshape(
            self.period, self.n, 1
        )

    def f(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        idx = t % self.period
        return self.A[idx] @ _column(x) + self.B[idx] @ _column(u) + self.d[idx]

    def h(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        idx = t % self.period
        return self.C[idx] @ _column(x) + self.D[idx] @ _column(u)


def _column(v: Vector) -> Vector:
    """Reshapes a vector into a column vector.

    The order is irrelevant for vectors, but cvxpy warns unless it is given explicitly
    and casadi does not accept it.
    """
    if isinstance(v, cp.Expression):
        return cp.reshape(v, (v.size, 1), order="C")
    return v.reshape((-1, 1))
