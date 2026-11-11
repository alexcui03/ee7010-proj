import numpy as np
import matplotlib.pyplot as plt


class AdaptiveVelocityControl:
    def __init__(self, dt: float, target_velocity: np.ndarray, adaptive_parameter: float):
        self.dt = dt
        self.target_velocity = target_velocity
        self.adaptive_rate = 0.1
        self.adaptive_parameter = adaptive_parameter

    def update(self, current_velocity: np.ndarray):
        error = self.target_velocity - current_velocity
        self.adaptive_parameter += self.adaptive_rate * error
        control_law = self.adaptive_parameter * error

        return current_velocity + control_law * self.dt


class Robot:
    def __init__(self, initial_velocity: np.ndarray):
        self.position = np.zeros(initial_velocity.shape)
        self.velocity = initial_velocity

    def update(self, velocity: np.ndarray, dt: float):
        self.velocity = velocity
        self.position = self.position + velocity * dt

    def simulate(
        self,
        controller: AdaptiveVelocityControl,
        duration: float,
        dt: float = 0.1
    ):
        times = [0.0]
        position_history = [self.position]
        velocity_history = [self.velocity]

        steps = int(duration / dt)
        current_time = 0.0
        for _ in range(steps):
            times.append(current_time)
            current_time += dt

            noise = np.random.normal(0, 0.01)
            new_velocity = controller.update(self.velocity) + noise
            self.update(new_velocity, dt)

            velocity_history.append(self.velocity)
            position_history.append(self.position)

        return position_history, velocity_history


def main():
    target_velocity = np.array([1.0])
    initial_velocity = np.array([0.0])

    robot = Robot(initial_velocity)
    controller = AdaptiveVelocityControl(0.1, target_velocity, 0.1)
    x_history, v_history = robot.simulate(controller, 10.0, 0.1)

    # Plot
    plt.plot(range(len(v_history)), v_history, label='Actual Velocity', linestyle='-')
    plt.axhline(y=target_velocity[0], color='r', linestyle='--', label='Target Velocity')
    plt.xlabel('Steps')
    plt.ylabel('Velocity')
    plt.legend()
    plt.show()

    # Plot (Path)
    plt.plot(range(len(x_history)), x_history, label='Actual Path', linestyle='-')
    plt.title('Model Predictive Control Example')
    plt.xlabel('Steps')
    plt.ylabel('Position')
    plt.legend()
    plt.show()


if __name__=="__main__":
    main()
