import numpy as np
from scipy.optimize import minimize
from typing import Callable

def cost_function(
    u: np.ndarray,
    x_initial: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    robot_dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray]
):
    x_predicted = robot_dynamics(x_initial, u)
    # cost: dX^T Q dX + u^T R u
    cost = np.dot((x_predicted - x_desired).T, np.dot(Q, x_predicted - x_desired)) + np.dot(u.T, np.dot(R, u))
    return cost

def optimal_control(
    robot_dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_initial: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: tuple[tuple[int, int], tuple[int, int]]
):
    u_guess = np.zeros(2)
    args = (x_initial, x_desired, Q, R, robot_dynamics)
    result = minimize(cost_function, u_guess, args=args, bounds=control_bounds, method='L-BFGS-B')
    return result.x

def simulate_robot(
    robot_dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x_initial: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: tuple[tuple[int, int], tuple[int, int]],
    num_steps: int = 50
):
    x_trajectory = np.zeros((num_steps + 1, x_initial.size))
    x_trajectory[0, :] = x_initial
    for t in range(num_steps):
        x_actual = x_trajectory[t, :]
        u_optimal = optimal_control(robot_dynamics, x_actual, x_desired, Q, R, control_bounds)
        print(u_optimal, cost_function(u_optimal, x_actual, x_desired, Q, R, robot_dynamics))
        x_trajectory[t + 1, :] = robot_dynamics(x_actual, u_optimal)
    return x_trajectory
