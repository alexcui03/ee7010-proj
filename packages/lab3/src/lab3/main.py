import numpy as np
import matplotlib.pyplot as plt
from .model import optimal_control, simulate_robot

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']

def robot_model(x: np.ndarray, u: np.ndarray):
    return np.array([x[0] + u[0], x[1] + u[1]])

def main():
    x_desired = np.array([5, 5])
    Q = np.eye(2) # 状态误差权重短阵
    R = np.eye(2) # 拴刺输入权重矩降

    control_bounds = ((-1, 1), (-1, 1))
    x_initial = np.array([0, 0])

    u_optimal = optimal_control(robot_model, x_initial, x_desired, Q, R, control_bounds)
    trajectory = simulate_robot(robot_model, x_initial, u_optimal)

    # Plot
    plt.plot(trajectory[:, 0], trajectory[:, 1], label='Robot Trajectory')
    plt.scatter(x_desired[0], x_desired[1], color='red', marker='x', label='Target Position')
    plt.title('Optimal Control in Robot Positioning')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()
