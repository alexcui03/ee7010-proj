import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import Callable


def cost_function(
    u: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x_current: np.ndarray,
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray]
):
    x_predicted = dynamics(x_current, u)
    x_delta = x_predicted - x_desired
    cost = np.dot(x_delta.T, np.dot(Q, x_delta)) + np.dot(u.T, np.dot(R, u))
    return cost


def model_predictive_control(
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_current: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: np.ndarray
):
    # Constraints, ineq: fun >= 0
    constraints = [
        {'type': 'ineq', 'fun': lambda u: -np.abs(u) + control_bounds}
    ]

    u_guess = np.zeros(np.shape(R)[0])
    result = minimize(
        lambda u: cost_function(u, x_desired, Q, R, x_current, dynamics),
        u_guess,
        constraints=constraints
    )
    u_optimal = result.x

    return u_optimal


def simulate(
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_initial: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: np.ndarray,
    num_steps: int = 50
):
    x_actual = x_initial

    trajectory = []
    for _ in range(num_steps):
        u_optimal = model_predictive_control(dynamics, x_actual, x_desired, Q, R, control_bounds)
        x_actual = dynamics(x_actual, u_optimal)
        trajectory.append(x_actual)

    trajectory = np.array(trajectory)
    return trajectory
