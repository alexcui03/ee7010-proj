import numpy as np
import matplotlib.pyplot as plt
from .model import simulate


plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'


# Vehicle dynamics model
def vehicle_dynamics(x: np.ndarray, u: np.ndarray):
    dt = 0.01 # time step
    d_delta = dt * u[1]
    x_delta = np.array([
        dt * u[0] * np.cos(x[2] + d_delta),
        dt * u[0] * np.sin(x[2] + d_delta),
        d_delta
    ])
    return x + x_delta


def main():
    Q = np.diag([100.0, 100.0, 10.0])
    R = np.diag([1.0, 1.0])
    control_bounds = np.array([1.0, 1.0])

    num_steps = 10000
    x_initial = np.array([0.0, 0.0, 2.0])
    x_desired = np.array([0.5, 5.0, 0.0])

    trajectory = simulate(
        vehicle_dynamics,
        x_initial,
        x_desired,
        Q,
        R,
        control_bounds,
        num_steps
    )

    # Plot the path tracking results
    plt.plot(trajectory[:, 0], trajectory[:, 1], label='Actual Path', linestyle='-')
    plt.scatter(x_desired[0], x_desired[1], color='r', marker='x', label='Desired Position')
    plt.title('Model Predictive Control Example')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.axis('equal')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
