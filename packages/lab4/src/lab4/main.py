import numpy as np
import matplotlib.pyplot as plt
from .model import simulate


plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'


# Vehicle dynamics model
def vehicle_dynamics(x: np.ndarray, u: np.ndarray):
    dt = 0.01 # time step
    x_next = x + dt * u # state equ.
    return x_next


def main():
    Q = np.diag([100.0])
    R = np.diag([0.1])
    control_bounds = np.array([1.0])

    num_steps = 100
    x_initial = np.array([0.0])
    x_desired = np.array([0.5])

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
    plt.plot(range(num_steps), trajectory, label='Actual Path', linestyle='-')
    plt.axhline(y=x_desired[0], color='r', linestyle='--', label='Desired Position')
    plt.title('Model Predictive Control Example')
    plt.xlabel('Steps')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
