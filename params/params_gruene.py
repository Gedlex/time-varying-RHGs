import cvxpy
import numpy as np

from controllers import EMPCProblem
from systems.system_base import Vector


class GrueneParams:
    def __init__(self) -> None:
        self.num_traj = 10
        self.num_steps = 50
        self.x_0 = np.linspace(-2, 2, 10).reshape(-1, 1)
        self.ctrl = self.Ctrl()

    class Ctrl(EMPCProblem):
        horizon = 8

        def stage_cost(self, x: Vector, u: Vector, t: int = 0) -> Vector:
            if isinstance(x, cvxpy.Expression):
                return cvxpy.quad_form(u, np.atleast_2d(1))
            return u.T @ u

        def h_x(self, x: Vector, t: int = 0) -> Vector:
            bound = 2 if (t % 24) < 12 else 1 / 2
            return np.array([[1], [-1]]) @ x - np.array([[bound], [bound]])

        def h_u(self, u: Vector, t: int = 0) -> Vector:
            return np.array([[1], [-1]]) @ u - np.array([[3], [3]])
