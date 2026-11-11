from typing import Callable
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def robot_dynamics(v: np.ndarray, u: np.ndarray):
    A = 1.0
    B = 0.1
    v_next = (1 - B) * v + A * u
    return v_next


def cost_function(
    u: np.ndarray,
    desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    current: np.ndarray,
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray]
):
    predicted = dynamics(current, u)
    delta = predicted - desired
    cost = np.dot(delta.T, np.dot(Q, delta)) + np.dot(u.T, np.dot(R, u))
    return cost


def model_predictive_control(
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    current: np.ndarray,
    desired: np.ndarray,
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
        lambda u: cost_function(u, desired, Q, R, current, dynamics),
        u_guess,
        constraints=constraints
    )
    u_optimal = result.x
    return u_optimal


def simulate(
    dynamics: Callable[[np.ndarray, np.ndarray], np.ndarray],
    v_initial: np.ndarray,
    v_desired: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    control_bounds: np.ndarray,
    num_steps: int = 50,
    dt: float = 0.1
):
    v_actual = v_initial

    v_history = [v_initial]
    x_history = [np.zeros(v_initial.shape)]
    for _ in range(num_steps):
        noise = np.random.normal(0, 0.05)
        u_optimal = model_predictive_control(dynamics, v_actual, v_desired, Q, R, control_bounds)
        v_actual = dynamics(v_actual, u_optimal) + noise
        v_history.append(v_actual)
        x_history.append(x_history[-1] + v_actual * dt)

    return v_history, x_history


def main():
    Q = np.diag([1.0])
    R = np.diag([0.1])
    control_bounds = np.array([0.5])

    num_steps = 100
    v_initial = np.array([0.0])
    v_desired = np.array([5.0])

    v_history, x_history = simulate(
        robot_dynamics,
        v_initial,
        v_desired,
        Q,
        R,
        control_bounds,
        num_steps
    )

    # Plot (Velocity)
    plt.plot(range(num_steps + 1), v_history, label='Actual Velocity', linestyle='-')
    plt.axhline(y=v_desired[0], color='r', linestyle='--', label='Desired Velocity')
    plt.title('Model Predictive Control Example')
    plt.xlabel('Steps')
    plt.ylabel('Velocity')
    plt.legend()
    plt.show()

    # Plot (Path)
    plt.plot(range(num_steps + 1), x_history, label='Actual Path', linestyle='-')
    # plt.axhline(y=v_desired[0], color='r', linestyle='--', label='Desired Velocity')
    plt.title('Model Predictive Control Example')
    plt.xlabel('Steps')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
