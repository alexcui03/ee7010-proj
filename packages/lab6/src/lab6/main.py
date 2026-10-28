import numpy as np
import matplotlib.pyplot as plt


plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'


class AdaptiveControl:
    def __init__(self, dt: float, initial_position: float, target_position: float):
        self.dt = dt
        self.position = initial_position
        self.target_position = target_position
        self.adaptive_parameter = 1.0
        self.disturbance_step = 0

    def update_position(self, control_input: float):
        error = self.target_position - self.position
        control_law = error + self.adaptive_parameter * np.sign(error)

        disturbance = 0.05 * np.sin(2 * np.pi * 0.2 * self.dt * self.disturbance_step)
        self.disturbance_step += 1

        self.adaptive_parameter += 0.01 * error * control_input
        self.position += control_law * self.dt + disturbance

        return self.position


def main():
    target_position = 2.0
    initial_position = 0.0
    dt = 0.1

    adaptive_control = AdaptiveControl(dt, initial_position, target_position)

    num_steps = 100
    positions = []
    target_positions = []

    for step in range(num_steps):
        t = step * dt
        adaptive_control.target_position = 2.0 * np.sin(2 * np.pi * 0.1 * t)
        target_positions.append(adaptive_control.target_position)

        control_input = 0.1
        current_position = adaptive_control.update_position(control_input)
        positions.append(current_position)

    # Plot
    plt.plot(range(num_steps), target_positions, label='Target Position', color='r', linestyle='--')
    plt.plot(range(num_steps), positions, label='Actual Position', linestyle='-')
    plt.xlabel('Steps')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__=="__main__":
    main()
