import numpy as np
from numpy import ndarray
from scipy.linalg import block_diag

from .linear_system import LinearSystem


class DSMSystem(LinearSystem):
    """Demand-side management system of M prosumers in an electric grid (Hall et al., 2022).

    Each prosumer has two states, its energy debt and its battery state of charge, and two
    inputs, its energy consumption and its battery charging/discharging. The reference
    consumption profile of shape (T, M) drives the energy debt and makes the system T-periodic.
    """

    def __init__(
        self, consumption: ndarray, alpha: float | None = None, beta: float = 0.9
    ) -> None:
        """Initializes the system.

        Args:
            consumption: Reference consumption of shape (T, M), which sets the period T and
                the number of prosumers M.
            alpha: Fraction of the battery charge kept from one time step to the next.
                Defaults to 0.9 ** (1 / T), so that 10% of the charge is lost per period.
            beta: Fraction of the charging input that reaches the battery.
        """
        T, M = consumption.shape
        alpha = 0.9 ** (1 / T) if alpha is None else alpha

        # Stack the agents block-diagonally
        A = block_diag(*M * [np.array([[1, 0], [0, alpha]])])
        B = block_diag(*M * [np.array([[1, 0], [0, beta]])])
        d = np.stack([-consumption, np.zeros((T, M))], axis=-1).reshape(T, 2 * M)

        super().__init__(
            A=np.tile(A, (T, 1, 1)),
            B=np.tile(B, (T, 1, 1)),
            C=np.tile(np.eye(2 * M), (T, 1, 1)),
            D=np.zeros((T, 2 * M, 2 * M)),
            d=d,
        )
