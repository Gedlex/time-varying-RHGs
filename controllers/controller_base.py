from abc import ABC
from typing import cast

import casadi
import cvxpy
import numpy as np


class ControllerBase(ABC):
    """Interface for the receding-horizon controllers.

    A controller builds its optimal control problem in `prob` over the decision variables
    `x` and `u`, which `solve` reads back as the planned trajectories.

    Attributes:
        sys: System the controller predicts with.
        params: Controller parameters such as the horizon N, costs, and constraints.
        prob: Optimal control problem, built by the controller.
        x: Planned state trajectory of shape (n, N + 1).
        u: Planned input trajectory of shape (m, N).
    """

    prob: cvxpy.Problem | casadi.Opti | None
    x: cvxpy.Variable | casadi.MX
    u: cvxpy.Variable | casadi.MX

    def __init__(self, sys, params):
        self.sys = sys
        self.params = params
        self.prob = None

    def _set_parameters(self, **kwargs):
        """
        Most controllers require setting parameters of the optimization problem like for example the initial condition

        This method will be called to set parameters right before calling the solver
        """
        if kwargs:
            raise NotImplementedError(
                f"_set_parameters is not implemented for this controller. Received parameters: {', '.join(f'{k}={v}' for k, v in kwargs.items())}."
            )
        else:
            return NotImplemented

    def solve(self, solver=None, options=None, verbose=False, **kwargs):
        if self.prob != None:
            if isinstance(self.prob, cvxpy.Problem):
                self._set_parameters(**kwargs)
                try:
                    self.prob.solve(
                        solver=solver or "SCS", **options or {}, verbose=verbose
                    )

                    if self.prob.status == cvxpy.OPTIMAL:
                        error_msg = None
                        control = cast(cvxpy.Variable, self.u).value
                        state = cast(cvxpy.Variable, self.x).value
                        dual_values = list(self.prob.solution.dual_vars.values())
                        solver_stats = self.prob.solver_stats
                    else:
                        error_msg = f"Solver did not achieve an optimal solution. Status: {self.prob.status}"
                        control, state, dual_values, solver_stats = 4 * (None,)
                except cvxpy.SolverError as e:
                    error_msg = f"Solver encountered an error. {e}"
                    control, state, dual_values, solver_stats = 4 * (None,)

            elif isinstance(self.prob, casadi.Opti):
                self._set_parameters(**kwargs)

                options = options or (
                    {"ipopt.print_level": 5, "print_time": 1}
                    if verbose
                    else {
                        "ipopt.print_level": 0,
                        "ipopt.sb": "yes",
                        "print_time": 0,
                    }
                )

                try:
                    self.prob.solver(solver or "ipopt", options)
                    sol = self.prob.solve()

                    if sol.stats()["success"]:
                        error_msg = None
                        u, x = cast(casadi.MX, self.u), cast(casadi.MX, self.x)
                        control = np.reshape(sol.value(u), u.shape)
                        state = np.reshape(sol.value(x), x.shape)
                        lam_g = np.atleast_1d(sol.value(self.prob.lam_g))

                        dual_values, cidx = [], 0
                        for val in self.prob.advanced.constraints():
                            n = val.numel()
                            dual_values.append(lam_g[cidx : cidx + n].reshape(-1, 1))
                            cidx += n
                        solver_stats = sol.stats()
                    else:
                        error_msg = (
                            "Solver was not successful with return status: "
                            f"{sol.stats()['return_status']}"
                        )
                        control, state, dual_values, solver_stats = 4 * (None,)
                except RuntimeError as e:
                    error_msg = f"Solver encountered an error. {e}"
                    control, state, dual_values, solver_stats = 4 * (None,)

            else:
                raise TypeError("Optimization problem type not supported!")
        else:
            raise RuntimeError("Optimization problem is not initialised!")

        return control, state, error_msg, dual_values, solver_stats
