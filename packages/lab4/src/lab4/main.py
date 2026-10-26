import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List


plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'


# Vehicle dynamics model
def vehicle_dynamics(x: np.ndarray, u: np.ndarray):
    dt = 0.01 # time step
    x_next = x + dt *u # state equ.
    return x_next


def cost_function(
    u: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x_current: np.ndarray
):
    x_predicted = vehicle_dynamics(x_current, u)
    x_delta = x_predicted - x_desired
    cost = np.dot(x_delta.T, np.dot(Q, x_delta)) + np.dot(u.T, np.dot(R, u))
    return cost


def model_predictive_control(
    x_current: np.ndarray,
    x_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: float
):
    # Constraints, ineq: fun >= 0
    constraints = [
        {'type': 'ineq', 'fun': lambda u: -np.abs(u) + control_bounds}
    ]

    u_guess = np.zeros(1)
    result = minimize(
        lambda u: cost_function(u, x_desired, Q, R, x_current),
        u_guess,
        constraints=constraints
    )
    u_optimal = result.x

    return u_optimal


def main():
    x_initial = np.array([0.0])
    Q = np.diag([100.0])
    R = np.diag([0.1])
    control_bounds = 1.0

    num_steps = 100
    x_desired = np.array([0.5])
    x_actual = x_initial

    trajectory = []
    for _ in range(num_steps):
        u_optimal = model_predictive_control(x_actual, x_desired, Q, R, control_bounds)
        x_actual = vehicle_dynamics(x_actual, u_optimal)
        trajectory.append(x_actual)

    trajectory = np.array(trajectory)

    # Plot the path tracking results
    plt.plot(range(num_steps), trajectory, label='Actual Path', linestyle='-')
    plt.axhline(y=x_desired[0], color='r', linestyle='--', label='Desired Position')
    plt.title('Model Predictive Control Example')
    plt.xlabel('Steps')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
