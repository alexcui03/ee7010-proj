import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'

class RobotController:
    def __init__(self, target_position: float):
        self.target_position = target_position
        self.k = 1.0      # 增益
        self.delta = 0.5  # 滑模面斜率

    def sliding_mode_control(self, current_position: float, velocity: float):
        error = current_position - self.target_position
        sliding_surface = error + self.delta * np.sign(error)
        control_input = -self.k * sliding_surface - velocity
        return control_input


def simulate_robot_motion(
    controller: RobotController,
    initial_position: float,
    initial_velocity: float,
    simulation_time: float,
    dt: float
):
    positions = [initial_position]
    velocities = [initial_velocity]

    steps = int(simulation_time / dt)
    for _ in range(steps):
        current_position = positions[-1]
        current_velocity = velocities[-1]

        control_input = controller.sliding_mode_control(current_position, current_velocity)

        noise = np.random.normal(0, 0.05)
        new_velocity = current_velocity + control_input * dt
        new_position = current_position + new_velocity * dt + noise

        positions.append(new_position)
        velocities.append(new_velocity)

    return positions, velocities


def main():
    target_position = 5.0
    initial_position = 0.0
    initial_velocity = 0.0
    simulation_time = 20.0
    dt = 0.1

    controller = RobotController(target_position)
    positions, velocities = simulate_robot_motion(controller, initial_position, initial_velocity, simulation_time, dt)

    plt.plot(np.arange(0,simulation_time+dt,dt), positions, label="Robot Position")
    plt.axhline(y = target_position, color = 'r', linestyle = '--', label = 'Target Position')
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__=="__main__":
    main()
