import cvxpy
import numpy as np


class GrueneParams:
    name = "EMPC"

    class ctrl:
        # Horizon
        N = 8

        # Define stage cost
        @staticmethod
        def stage_cost(x, u, t=None):
            if isinstance(x, cvxpy.Expression):
                return cvxpy.quad_form(u, np.atleast_2d(1))
            else:
                return u.T @ u

        # State constraints
        @staticmethod
        def h_x(x, t):
            if (t % 24) < 12:
                constraint = np.array([[1], [-1]]) @ x - np.array([[2], [2]])
            else:
                constraint = np.array([[1], [-1]]) @ x - np.array([[1 / 2], [1 / 2]])

            return constraint

        # Input constraints
        def h_u(u, t):
            return np.array([[1], [-1]]) @ u - np.array([[3], [3]])

    class sim:
        num_steps = 50
        num_traj = 10
        x_0 = np.linspace(-2, 2, 10).reshape(-1, 1)
