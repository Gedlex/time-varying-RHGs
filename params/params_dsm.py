import warnings
from pathlib import Path
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from numpy import ndarray

from controllers import EMPCProblem
from systems.system_base import Vector
from utils import check_convexity

Dataset = Literal["newyork", "household"]


class DSMPCParams:
    def __init__(
        self,
        period: int = 24,
        M: int = 10,
        M_passive: int = 5,
        dataset: Dataset = "newyork",
        **kwargs,
    ) -> None:
        self.M = M  # number of active agents
        self.M_passive = M_passive  # number of passive agents

        self.num_traj = 5
        self.num_steps = 48
        if dataset == "newyork":
            self.x_0 = [
                np.tile(np.array([9.9 / 4 * i, 14.9 / 4 * i]), M) for i in range(5)
            ]
        else:
            self.x_0 = [np.tile([2 / 4 * i, 14.9 / 4 * i], M) for i in range(5)]
        self.ctrl = self.Ctrl(period, M, M_passive, dataset, **kwargs)

    class Ctrl(EMPCProblem):
        horizon: int
        gamma_1: ndarray
        gamma_2: ndarray
        rho_1: ndarray
        rho_2: ndarray
        q_max: ndarray
        zeta_max: ndarray
        s_max: ndarray
        e_max: ndarray
        e_min: ndarray
        l_max: ndarray
        l_min: ndarray

        def __init__(
            self,
            period: int,
            M: int,
            M_passive: int,
            dataset: Dataset = "newyork",
            verbose: bool = False,
            **kwargs,
        ) -> None:
            self.period = period
            ones = np.ones((period, M))

            # Define cost parameters
            rho_1 = 1 * ones  # [$/kWh]
            rho_2 = 0.5 * ones  # [$/kWh]
            for i in [6, 7, 8, 9]:
                rho_1[i::12] *= 1.2
                rho_2[i::12] *= 2

            # Define constraint parameters
            zeta_max = 10 * ones
            zeta_max[23::24, :] = 1

            # Default values of the independent parameters
            defaults = {
                "horizon": 24,
                "gamma_1": 5 * ones,
                "gamma_2": 0.1 * ones,
                "rho_1": rho_1,
                "rho_2": rho_2,
                "q_max": 15 * ones,
                "zeta_max": zeta_max,
                "s_max": 10.5 * ones,
                "e_max": 15 * ones,  # [kW]
                "e_min": 0.05 * ones,  # [kW]
                "l_max": 15 * ones,
                "l_min": (0 if dataset == "newyork" else -15) * ones,
            }
            derived = ["zeta_min", "s_min", "L_max", "L_min"]
            unknown = kwargs.keys() - defaults.keys() - set(derived)
            if unknown:
                raise TypeError(f"Unknown parameters: {sorted(unknown)}")
            for key, default in defaults.items():
                setattr(self, key, kwargs.get(key, default))

            # Define/compute derived parameters
            self.zeta_min = kwargs.get("zeta_min", -self.zeta_max)
            self.s_min = kwargs.get("s_min", -self.s_max)
            self.L_max = kwargs.get("L_max", self.l_max.sum(axis=1))
            self.L_min = kwargs.get("L_min", self.l_min.sum(axis=1))

            data = DSMPCParams._load_data(dataset, period)
            self.start_date, self.end_date = data.index[0], data.index[-1]
            self.consumption, self.solar, self.passive_load, self.data, agents = (
                DSMPCParams._filter_data(data, M, M_passive)
            )

            self.Q, self.R, self.c = self._compute_cost_matrices()
            self.X, self.c_x, self.U, self.c_u = self._compute_constraint_matrices()

            if verbose:
                print(
                    f"Agents: {agents}\n"
                    f"Loaded {dataset} data for {M} agents from {self.start_date} to "
                    f"{self.end_date}\n"
                    f"Cost matrices: Q {self.Q.shape}, R {self.R.shape}, c {self.c.shape}\n"
                    f"Constraint matrices: X {self.X.shape}, c_x {self.c_x.shape}, "
                    f"U {self.U.shape}, c_u {self.c_u.shape}"
                )
                check_convexity(Q=self.Q, R=self.R)

        def stage_cost(self, x: Vector, u: Vector, t: int = 0) -> Vector:
            idx = t % self.period
            return (
                1 / 2 * self._quad_form(x, self.Q[idx, :])
                + 1 / 2 * self._quad_form(u, self.R[idx, :])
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
        def _quad_form(x: Vector, P: ndarray) -> Vector:
            if isinstance(x, cp.Expression):
                return cp.quad_form(x, P)
            return x.T @ P @ x

    @staticmethod
    def _load_data(dataset: Dataset, period: int) -> pd.DataFrame:
        """Loads `period` hours of a dataset, starting at its hardcoded start date.

        Returns:
            A dataframe with an hourly datetime index and the columns `consumption` and
            `all_solar` [kW] per agent, i.e., with a column multi-index of the form
            (quantity, agent).
        """
        if dataset == "newyork":
            data = DSMPCParams._load_newyork(period)
        elif dataset == "household":
            data = DSMPCParams._load_household(period)
        else:
            raise ValueError(
                f"Unknown dataset: {dataset}. Choose 'newyork' or 'household'."
            )

        if len(data) < period:
            raise ValueError(
                f"The {dataset} dataset only has {len(data)} hours of data after "
                f"{data.index[0]}, but a period of {period} hours was requested."
            )
        if data.isna().any().any():
            warnings.warn(f"The {dataset} data contains missing values, set to zero.")
            data = data.fillna(0)
        return data

    @staticmethod
    def _load_newyork(period: int) -> pd.DataFrame:
        """Loads the processed Pecan Street data of New York."""
        start_date = pd.Timestamp("2019-05-02 00:00:00", tz="US/Eastern")
        remove_agents = ["950", "1240"]

        filepath = Path(__file__).parent / "processed_data_newyork.csv"
        data = pd.read_csv(
            filepath, engine="python", encoding="ISO-8859-1", header=[0, 1], index_col=0
        )
        data.index = pd.to_datetime(data.index, utc=False)

        end_date = start_date + pd.Timedelta(hours=period - 1)
        agents = data.columns.get_level_values(1).unique().drop(remove_agents)
        data = data.loc[
            start_date:end_date, pd.IndexSlice[["consumption", "all_solar"], agents]
        ].copy()

        # Scale down solar data (as too much solar energy is produced)
        data["all_solar"] *= 0.35
        return data

    @staticmethod
    def _load_household(period: int) -> pd.DataFrame:
        """Loads the Open Power System Data household data of southern Germany.

        The data contains cumulative energy readings [kWh] of the grid import/export,
        the PV generation, and the battery storage of 11 small businesses and
        residential households in hourly resolution (see README.md).
        """
        start_date = pd.Timestamp("2016-06-01 00:00:00", tz="Europe/Berlin")
        remove_agents = ["public2"]

        filepath = Path(__file__).parent / "household_data_60min_singleindex.csv"
        data = pd.read_csv(
            filepath,
            index_col="utc_timestamp",
            parse_dates=["utc_timestamp"],
            usecols=lambda col: col not in ["cet_cest_timestamp", "interpolated"],
        )
        data = data.tz_convert(start_date.tz)

        # Split the columns DE_KN_<agent>_<device> into a (device, agent) multi-index
        cols = data.columns.str.removeprefix("DE_KN_").str.split("_", n=1)
        data.columns = pd.MultiIndex.from_tuples(
            [(device, agent) for agent, device in cols], names=["device", "agent"]
        )

        # Convert the cumulative energy [kWh] to the mean power per hour [kW]
        data = data.diff()

        # Select the period and the agents
        end_date = start_date + pd.Timedelta(hours=period - 1)
        agents = data.columns.get_level_values("agent").unique().drop(remove_agents)
        data = data.loc[start_date:end_date, pd.IndexSlice[:, agents]]

        def device_sum(prefix: str) -> pd.DataFrame:
            """Sums the devices starting with prefix per agent (zero if none)."""
            mask = data.columns.get_level_values("device").str.startswith(prefix)
            summed = data.loc[:, mask].T.groupby(level="agent").sum(min_count=1).T
            return summed.reindex(columns=agents, fill_value=0.0)

        # The consumption is the total load of the agent (without its own generation)
        solar = device_sum("pv")
        consumption = (
            device_sum("grid_import")
            - device_sum("grid_export")
            + device_sum("storage_decharge")
            - device_sum("storage_charge")
            + solar
        ).clip(lower=0)

        # Scale down the industrial agents (since they consume order of magnitudes more)
        industrial = agents.str.startswith("industrial")
        consumption.loc[:, industrial] *= 0.1
        solar.loc[:, industrial] *= 0.1

        # Scale down solar data (as too much solar energy is produced)
        solar *= 0.35

        return pd.concat(
            {"consumption": consumption, "all_solar": solar},
            axis=1,
            names=["quantity", "agent"],
        )

    @staticmethod
    def _filter_data(
        data: pd.DataFrame, num_agents: int, num_passive_agents: int
    ) -> tuple[ndarray, ndarray, ndarray, pd.DataFrame, list[str]]:
        """Selects the first agents from the data.

        Returns:
            The consumption and solar generation of shape (period, num_agents),
            the passive load of shape (period,), the filtered data, and the selected
            agent ids.
        """
        agent_ids = list(data.columns.get_level_values(1).unique())
        if num_agents > len(agent_ids):
            raise ValueError(
                f"Requested {num_agents} agents, but there are only {len(agent_ids)}."
            )
        selected_agents = agent_ids[:num_agents]
        filtered_data = data.loc[:, pd.IndexSlice[:, selected_agents]]

        consumption = filtered_data["consumption"].to_numpy()
        passive_load = consumption[:, :num_passive_agents].sum(axis=1)
        solar = filtered_data["all_solar"].to_numpy()
        return consumption, solar, passive_load, filtered_data, selected_agents
