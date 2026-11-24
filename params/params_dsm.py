from collections.abc import Sequence
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from numpy import ndarray

from controllers import EMPCProblem
from systems.system_base import Vector
from utils import check_convexity


class DSMPCParams:
    def __init__(
        self, period: int = 24, M: int = 10, M_passive: int = 5, **kwargs
    ) -> None:
        self.M = M  # number of active agents
        self.M_passive = M_passive  # number of passive agents
        self.ctrl = self.Ctrl(period, M, M_passive, **kwargs)

    class Ctrl(EMPCProblem):
        def __init__(
            self, period: int, M: int, M_passive: int, verbose: bool = False, **kwargs
        ) -> None:
            # Define horizon
            self.horizon = 24
            self.period = period

            # Define cost parameters
            self.gamma_1 = 5 * np.ones((period, M))
            self.gamma_2 = 0.1 * np.ones((period, M))
            self.rho_1 = 1 * np.ones((period, M))  # [$/kWh]
            self.rho_2 = 0.5 * np.ones((period, M))  # [$/kWh]
            for i in [6, 7, 8, 9]:
                self.rho_1[i::12] *= 1.2
                self.rho_2[i::12] *= 2

            # Define constraint parameters
            self.q_max = 15 * np.ones([period, M])
            self.zeta_max = 10 * np.ones([period, M])
            self.zeta_max[23::24, :] = 1
            self.zeta_min = -self.zeta_max
            self.s_max = 10.5 * np.ones([period, M])
            self.s_min = -self.s_max
            self.e_max = 15 * np.ones([period, M])  # [kW]
            self.e_min = 0.05 * np.ones([period, M])  # [kW]
            self.l_max = 15 * np.ones([period, M])
            self.l_min = 0 * np.ones([period, M])
            self.L_max = 1 * self.l_max.sum(axis=1)
            self.L_min = 1 * self.l_min.sum(axis=1)

            # Overwrite parameters with keyword arguments
            for key, value in kwargs.items():
                if not hasattr(self, key):
                    raise TypeError(f"Unknown parameter: {key}")
                setattr(self, key, value)

            # Load the data for New York within the period
            self.start_date = pd.Timestamp("2019-05-02 00:00:00", tz="US/Eastern")
            self.end_date = self.start_date + pd.Timedelta(hours=period - 1)
            data = DSMPCParams._load_data(city="newyork")
            data = data.loc[self.start_date : self.end_date, :]
            self.consumption, self.solar, self.passive_load, self.data, agents = (
                DSMPCParams._filter_data(
                    data, M, M_passive, remove_agents=["950", "1240"]
                )
            )

            # Scale down solar data (as too much solar energy is produced)
            self.solar *= 0.35

            self.Q, self.R, self.c = self._compute_cost_matrices()
            self.X, self.c_x, self.U, self.c_u = self._compute_constraint_matrices()

            if verbose:
                print(
                    f"Agents: {agents}\n"
                    f"Loaded data for {M} agents from {self.start_date} to {self.end_date}\n"
                    f"Cost matrices: Q {self.Q.shape}, R {self.R.shape}, c {self.c.shape}\n"
                    f"Constraint matrices: X {self.X.shape}, c_x {self.c_x.shape}, "
                    f"U {self.U.shape}, c_u {self.c_u.shape}"
                )
                check_convexity(Q=self.Q, R=self.R)

        def stage_cost(self, x: Vector, u: Vector, t: int = 0) -> Vector:
            idx = t % self.period
            if isinstance(x, cp.Expression):
                return (
                    1 / 2 * cp.quad_form(x, self.Q[idx, :])
                    + 1 / 2 * cp.quad_form(u, self.R[idx, :])
                    + self.c[idx, :] @ u
                )
            return (
                1 / 2 * x.T @ self.Q[idx, :] @ x
                + 1 / 2 * u.T @ self.R[idx, :] @ u
                + self.c[idx, :] @ u
            )

        def h_x(self, x: Vector, t: int = 0) -> Vector:
            idx = t % self.period
            return self.X[idx, :] @ x - self.c_x[idx, :]

        def h_u(self, u: Vector, t: int = 0) -> Vector:
            idx = t % self.period
            return self.U[idx, :] @ u - self.c_u[idx, :]

        def _aggregate_load(self) -> ndarray:
            """Uncontrolled aggregate load of shape (period,)."""
            return -self.solar.sum(axis=1) + self.passive_load

        def _compute_cost_matrices(self) -> tuple[ndarray, ndarray, ndarray]:
            """Builds the stage cost 1/2(|x|Q + |u|R) + cu for every time of the period.

            Returns:
                Q of shape (period, 2M, 2M), R of shape (period, 2M, 2M), and c of shape
                (period, 1, 2M), with the states and inputs ordered agent by agent.
            """
            P, M = self.rho_1.shape
            agg_load = self._aggregate_load()

            # Diagonal state cost with the weights of each agent next to each other
            q = 2 * np.stack([self.gamma_1, self.gamma_2], axis=-1).reshape(P, 2 * M)
            Q = np.stack([np.diag(q_t) for q_t in q])

            # Coupled input cost: block (i, j) is rho_1[t, i] * ones(2, 2), doubled for i = j
            weights = self.rho_1[:, :, None] * (np.ones((M, M)) + np.eye(M))
            R = np.kron(weights, np.ones((1, 2, 2)))

            # Linear input cost, the same for both inputs of an agent
            const = (
                self.rho_1 * agg_load[:, None] - self.rho_2 * self.solar + self.rho_2
            )
            c = np.repeat(const, 2, axis=1)[:, None, :]
            return Q, R, c

        def _compute_constraint_matrices(
            self,
        ) -> tuple[ndarray, ndarray, ndarray, ndarray]:
            """Builds the constraints for every time of the period.

            Returns:
                X of shape (period, 4M, 2M), c_x of shape (period, 4M), U of shape
                (period, 6M + 2, 2M), and c_u of shape (period, 6M + 2). The last two
                rows of U and c_u limit the aggregate load of all agents.
            """
            P, M = self.zeta_max.shape
            agg_load = self._aggregate_load()

            # State constraints per agent: zeta_min <= zeta <= zeta_max and 0 <= q <= q_max
            X_agent = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
            X = np.tile(np.kron(np.eye(M), X_agent), (P, 1, 1))
            c_x = np.stack(
                [self.zeta_max, -self.zeta_min, self.q_max, np.zeros((P, M))], axis=-1
            ).reshape(P, 4 * M)

            # Input constraints per agent: bounds on e, s, and the net load e + s
            U_agent = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]])
            U_coupled = np.vstack([np.ones((1, 2 * M)), -np.ones((1, 2 * M))])
            U = np.tile(np.vstack([np.kron(np.eye(M), U_agent), U_coupled]), (P, 1, 1))
            c_u_agents = np.stack(
                [
                    self.e_max,
                    -self.e_min,
                    self.s_max,
                    -self.s_min,
                    self.l_max + self.solar,
                    -self.l_min - self.solar,
                ],
                axis=-1,
            ).reshape(P, 6 * M)
            c_u_coupled = np.stack(
                [self.L_max - agg_load, -self.L_min + agg_load], axis=-1
            )
            c_u = np.hstack([c_u_agents, c_u_coupled])
            return X, c_x, U, c_u

    @staticmethod
    def _load_data(city: str = "newyork") -> pd.DataFrame:
        filepath = Path(__file__).parent / f"processed_data_{city}.csv"
        data = pd.read_csv(
            filepath, engine="python", encoding="ISO-8859-1", header=[0, 1], index_col=0
        )
        data.index = pd.to_datetime(data.index, utc=False)
        return data

    @staticmethod
    def _filter_data(
        data: pd.DataFrame,
        num_agents: int,
        num_passive_agents: int,
        remove_agents: Sequence[str] = (),
    ) -> tuple[ndarray, ndarray, ndarray, pd.DataFrame, list[str]]:
        """Selects the first agents, excluding remove_agents, from the data.

        Returns:
            The consumption and solar generation of shape (period, num_agents),
            the passive load of shape (period,), the filtered data, and the selected
            agent ids.
        """
        agent_ids = [
            agent
            for agent in data.columns.get_level_values(1).unique()
            if agent not in remove_agents
        ]
        selected_agents = agent_ids[:num_agents]
        filtered_data = data.loc[:, pd.IndexSlice[:, selected_agents]]

        consumption = filtered_data.consumption.to_numpy()
        passive_load = consumption[:, :num_passive_agents].sum(axis=1)
        solar = filtered_data.all_solar.to_numpy()
        return consumption, solar, passive_load, filtered_data, selected_agents
