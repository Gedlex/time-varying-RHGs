from typing import Literal, Protocol, cast

import casadi
import cvxpy
from numpy import ndarray

from systems import SystemBase
from systems.system_base import Vector

from .controller_base import ControllerBase


class EMPCProblem(Protocol):
    """Cost and constraints of an economic MPC problem."""

    horizon: int

    def stage_cost(self, x: Vector, u: Vector, t: int = 0) -> Vector:
        """Returns the stage cost of state x and input u at time t."""
        ...

    def h_x(self, x: Vector, t: int = 0) -> Vector:
        """Returns the state constraints at time t, satisfied where h_x(x, t) <= 0."""
        ...

    def h_u(self, u: Vector, t: int = 0) -> Vector:
        """Returns the input constraints at time t, satisfied where h_u(u, t) <= 0."""
        ...


class EMPC(ControllerBase):
    """Construct and solve EMPC Problem"""

    def __init__(
        self,
        system: SystemBase,
        params: EMPCProblem,
        backend: Literal["cvxpy", "casadi"] = "cvxpy",
    ):
        self.system = system
        self.h_x = params.h_x
        self.h_u = params.h_u
        self.horizon = params.horizon
        self.stage_cost = params.stage_cost

        if backend == "cvxpy":
            self.prob = cvxpy.Problem(cvxpy.Minimize(0))
        elif backend == "casadi":
            self.prob = casadi.Opti()
        else:
            raise ValueError(
                "Invalid backend specified. Choose either cvxpy or casadi."
            )

    def _setup_problem(
        self,
        t: int = 0,
        x_0: ndarray | None = None,
        x_T: ndarray | None = None,
        periodic: bool = False,
    ) -> None:
        # Define decision variables (cvxpy or casadi)
        if isinstance(self.prob, cvxpy.Problem):
            self.x = cvxpy.Variable((self.system.n, self.horizon + 1))
            self.u = cvxpy.Variable((self.system.m, self.horizon))
        else:
            self.prob = casadi.Opti()
            self.x = self.prob.variable(self.system.n, self.horizon + 1)
            self.u = self.prob.variable(self.system.m, self.horizon)

        # Define objective
        objective = sum(
            self.stage_cost(self.x[:, k], self.u[:, k], t=t + k)
            for k in range(self.horizon)
        )

        # Define dynamics constraints
        self.dyn_constraints = []
        for k in range(self.horizon):
            self.dyn_constraints += [
                self.x[:, k + 1 : k + 2]
                == self.system.f(self.x[:, k], self.u[:, k], t=t + k)
            ]

        # Define input constraints
        self.input_constraints = []
        for k in range(self.horizon):
            self.input_constraints += [self.h_u(self.u[:, k], t=t + k) <= 0]

        # Define state constraints
        self.state_constraints = [] if x_0 is None else [self.x[:, 0] == x_0]
        for k in range(self.horizon + 1):
            self.state_constraints += [self.h_x(self.x[:, k], t=t + k) <= 0]

        # Define terminal constraints
        self.state_constraints += (
            [] if x_T is None else [self.x[:, self.horizon] == x_T]
        )
        self.state_constraints += (
            [] if not periodic else [self.x[:, 0] == self.x[:, self.horizon]]
        )

        # Setup solver (cvxpy or casadi)
        if isinstance(self.prob, cvxpy.Problem):
            self.prob = cvxpy.Problem(
                cvxpy.Minimize(cast(cvxpy.Expression, objective)),
                self.dyn_constraints + self.state_constraints + self.input_constraints,
            )
        elif isinstance(self.prob, casadi.Opti):
            self.prob.minimize(cast(casadi.MX, objective))
            self.prob.subject_to(
                self.dyn_constraints + self.state_constraints + self.input_constraints
            )

    def _set_parameters(self, **kwargs) -> None:
        self._setup_problem(**kwargs)
