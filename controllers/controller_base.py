from abc import ABC
from typing import Any, cast

import casadi
import cvxpy
import numpy as np
from numpy import ndarray

# Optimal inputs, optimal states, error message, dual variables, and solver statistics
type Solution = tuple[ndarray | None, ndarray | None, str | None, list | None, Any]


class ControllerBase(ABC):
    """Interface for the receding-horizon controllers.

    A controller builds its optimal control problem in `prob` over the decision
    variables `x` and `u`, which `solve` reads back as the planned trajectories.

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

    def _set_parameters(self, **kwargs):
        """Sets the problem parameters, called by `solve` right before solving.

        Override this in controllers whose problem depends on parameters such as x_0.

        Args:
            **kwargs: Problem parameters passed to `solve`.

        Raises:
            NotImplementedError: If parameters are passed but the controller does not
                override this method.
        """
        if kwargs:
            received = ", ".join(f"{k}={v}" for k, v in kwargs.items())
            raise NotImplementedError(
                f"_set_parameters is not implemented for this controller. "
                f"Received parameters: {received}."
            )
        else:
            return NotImplemented

    def solve(
        self,
        solver: str | None = None,
        options: dict[str, Any] | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> Solution:
        """Sets the problem parameters and solves the optimal control problem.

        Args:
            solver: Solver name. Defaults to SCS for cvxpy and IPOPT for casadi.
            options: Options passed to the solver.
            verbose: Whether to print the solver output.
            **kwargs: Problem parameters passed to `_set_parameters`, such as t and x_0.

        Returns:
            The planned inputs, the planned states, an error message, the dual values of
            the constraints, and the solver statistics. If the solver fails, the error
            message describes why and all other entries are None.

        Raises:
            RuntimeError: If the controller has not built a problem.
        """
        self._set_parameters(**kwargs)
        if isinstance(self.prob, cvxpy.Problem):
            return self._solve_cvxpy(self.prob, solver, options, verbose)
        if isinstance(self.prob, casadi.Opti):
            return self._solve_casadi(self.prob, solver, options, verbose)
        raise RuntimeError("Optimization problem is not initialised!")

    def _solve_cvxpy(
        self,
        prob: cvxpy.Problem,
        solver: str | None,
        options: dict[str, Any] | None,
        verbose: bool,
    ) -> Solution:
        """Solves a cvxpy problem; see `solve`."""
        try:
            prob.solve(solver=solver or "SCS", **options or {}, verbose=verbose)
        except cvxpy.SolverError as e:
            return None, None, f"Solver encountered an error. {e}", None, None

        if prob.status != cvxpy.OPTIMAL:
            error_msg = (
                f"Solver did not achieve an optimal solution. Status: {prob.status}"
            )
            return None, None, error_msg, None, None

        u, x = cast(cvxpy.Variable, self.u), cast(cvxpy.Variable, self.x)
        dual_values = list(prob.solution.dual_vars.values())
        return u.value, x.value, None, dual_values, prob.solver_stats

    def _solve_casadi(
        self,
        prob: casadi.Opti,
        solver: str | None,
        options: dict[str, Any] | None,
        verbose: bool,
    ) -> Solution:
        """Solves a casadi problem; see `solve`."""
        options = options or (
            {"ipopt.print_level": 5, "print_time": 1}
            if verbose
            else {"ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": 0}
        )
        prob.solver(solver or "ipopt", options)

        try:
            sol = prob.solve()
        except RuntimeError as e:
            return None, None, f"Solver encountered an error. {e}", None, None

        stats = sol.stats()
        if not stats["success"]:
            error_msg = f"Solver failed with return status: {stats['return_status']}"
            return None, None, error_msg, None, None

        u, x = cast(casadi.MX, self.u), cast(casadi.MX, self.x)
        control = np.reshape(sol.value(u), u.shape)
        state = np.reshape(sol.value(x), x.shape)

        lam_g = np.atleast_1d(sol.value(prob.lam_g))
        dual_values, cidx = [], 0
        for constraint in prob.advanced.constraints():
            n = constraint.numel()
            dual_values.append(lam_g[cidx : cidx + n].reshape(-1, 1))
            cidx += n
        return control, state, None, dual_values, stats
