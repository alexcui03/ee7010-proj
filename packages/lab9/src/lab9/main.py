import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import time
import threading

class Model:
    def __init__(self) -> None:
        self.friction = 0.5
        self.mass = 10.0

    def system_dynamics(self, x: np.ndarray, u: np.ndarray, dt: float):
        # x = [position, velocity], v = force
        mat_a = np.array([[0, 1], [0, -self.friction / self.mass]])
        b = np.array([0, 1 / self.mass])
        return x + dt * (mat_a @ x + b * u)

class RealtimeVelocityController:
    def __init__(
        self,
        model: Model,
        target_velocity: np.ndarray,
        noise: float = 0.0,
        mpc_horizon: int = 10
    ) -> None:
        self.model = model
        self.target_velocity = target_velocity

        self.dt_scale = 0.05
        self.dt = 0.1
        self.noise = noise
        self.speed_weight = 100.0
        self.control_weight = 0.1
        self.mpc_horizon = mpc_horizon

        self.optimization_interval = 50
        self.speed_threshold = 0.5
        self.thread_running = True
        self.current_time = 0

        self.history = {
            'time': [],
            'tracking_errors': [],
            'control_efforts': [],
            'speed_weights': [],
            'control_weights': []
        }

    def wait(self, t: float):
        time.sleep(t * self.dt_scale)

    def objective(self, u: np.ndarray, x: np.ndarray, target_velocity: np.ndarray):
        assert u.size == self.mpc_horizon
        assert target_velocity.size == self.mpc_horizon

        cost = 0
        predict_x = x
        for i in range(self.mpc_horizon):
            predict_x = self.model.system_dynamics(predict_x, u[i], self.dt)
            cost += self.speed_weight * (predict_x[1] - target_velocity[i]) ** 2
            cost += self.control_weight * u[i] ** 2

        return cost

    def mpc(self, x: np.ndarray, target_velocity: np.ndarray):
        initial_u = np.zeros(self.mpc_horizon) # initial input
        bounds = [(-10, 10) for _ in range(self.mpc_horizon)]

        result = minimize(
            self.objective,
            initial_u,
            args=(x, target_velocity),
            method='L-BFGS-B',
            bounds=bounds
        )

        return result.x[0]

    def optimization(
        self,
        states: list,
        controls: np.ndarray
    ):
        current_iteration = 0
        time_iteration = 0
        wait_time = self.dt * self.optimization_interval

        self.history['tracking_errors'].append(0)
        self.history['control_efforts'].append(0)
        self.history['speed_weights'].append(self.speed_weight)
        self.history['control_weights'].append(self.control_weight)
        self.history['time'].append(self.current_time)

        while self.thread_running:
            # wait for enough data
            if len(states) < self.optimization_interval:
                self.wait(wait_time)
                time_iteration += 1
                continue

            # get recent data
            start_idx = max(0, len(states) - self.optimization_interval)
            recent_states = np.array(states[start_idx :])
            recent_controls = np.array(controls[start_idx :])
            recent_targets = self.target_velocity[start_idx : start_idx + len(recent_states)]
            if len(recent_targets) < len(recent_states):
                remains_count = len(recent_states) - len(recent_targets)
                recent_targets = np.append(
                    recent_targets,
                    np.ones(remains_count) * recent_targets[-1]
                )

            tracking_error = np.mean((recent_states[:, 1] - recent_targets) ** 2)
            control_effort = np.mean(recent_controls ** 2)

            # record histroy
            self.history['tracking_errors'].append(tracking_error)
            self.history['control_efforts'].append(control_effort)
            self.history['speed_weights'].append(self.speed_weight)
            self.history['control_weights'].append(self.control_weight)
            self.history['time'].append(self.current_time)

            # realtime optimization
            if tracking_error > self.speed_threshold:
                self.speed_weight = min(self.speed_weight * 1.1, 1000)
            elif tracking_error < self.speed_threshold / 2:
                self.speed_weight = max(self.speed_weight * 0.5, 10)

            # update control_weight per 5 controls
            if current_iteration % 5 == 0:
                if control_effort > 5:
                    self.control_weight = min(self.control_weight * 1.05, 1.0)
                elif control_effort < 1:
                    self.control_weight = max(self.control_weight * 0.95, 0.01)

            self.wait(wait_time)
            current_iteration += 1
            time_iteration += 1

    def simulation(self, duration: float = 30, dt: float = 0.1):
        self.dt = dt
        steps = int(duration / self.dt)

        x = np.array([0, 0])
        states = [x.copy()]
        controls = []

        self.thread_running = True
        thread = threading.Thread(
            target=self.optimization,
            args=(states, controls),
            daemon=True
        )
        thread.start()

        for step in range(steps):
            target_velocity = self.target_velocity[step : step + self.mpc_horizon]
            if len(target_velocity) < self.mpc_horizon:
                remains_count = self.mpc_horizon - len(target_velocity)
                target_velocity = np.append(
                    target_velocity,
                    np.ones(remains_count) * target_velocity[-1]
                )

            u = self.mpc(x, target_velocity)
            controls.append(u)

            x = self.model.system_dynamics(x, u, self.dt) + np.random.normal(0, self.noise)
            states.append(x.copy())

            self.wait(self.dt)
            self.current_time = self.dt * step

        self.thread_running = False

        return {
            'time': np.arange(0, duration + self.dt, self.dt),
            'states': np.array(states),
            'controls': np.array(controls)
        }

def main():
    duration = 30
    dt = 0.1

    steps = int(duration / dt)
    target_velocity = np.zeros(steps)
    for t in range(steps):
        if t < 50:  # 0-5s
            target_velocity[t] = 0.2 * t
        elif t < 100:  # 5-10s
            target_velocity[t] = 10.0 - 0.1 * (t - 50)
        elif t < 150:  # 10-15s
            target_velocity[t] = 5.0 + 0.1 * (t - 100)
        elif t < 200:  # 15-20s
            target_velocity[t] = 10.0 - 0.05 * (t - 150)
        elif t < 250:  # 20-25s
            target_velocity[t] = 7.5 - 0.15 * (t - 200)
        else:  # 25-30s
            target_velocity[t] = 0.0

    model = Model()
    controller = RealtimeVelocityController(model, target_velocity, noise=0.01)
    result = controller.simulation(duration, dt)
    history = controller.history

    plt.figure(figsize=(15, 12))

    plt.subplot(4, 1, 1)
    plt.plot(result['time'][: -1], target_velocity, 'r--', label='Target Velocity')
    plt.plot(result['time'], result['states'][:, 1], 'b-', label='Actual Velocity')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.xlim(0, duration)
    plt.grid(True)

    plt.subplot(4, 1, 2)
    plt.plot(result['time'][: -1], result['controls'], 'g-')
    plt.ylabel('Control Force (N)')
    plt.xlim(0, duration)
    plt.grid(True)

    plt.subplot(4, 1, 3)
    plt.plot(result['time'], result['states'][:, 0], 'm-')
    plt.ylabel('Position (m)')
    plt.xlabel('Time (s)')
    plt.xlim(0, duration)
    plt.grid(True)

    if history['tracking_errors']:
        plt.subplot(4, 1, 4)
        # opt_time = np.arange(len(history['tracking_errors'])) * controller.optimization_interval * dt
        opt_time = history['time']

        ax1 = plt.gca()
        ax1.plot(opt_time, history['tracking_errors'], 'b-', label='Tracking Error')
        ax1.set_ylabel('Tracking Error', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        ax1.grid(True)

        ax2 = ax1.twinx()
        ax2.plot(opt_time, history['speed_weights'], 'r--', label='Speed Weight')
        ax2.plot(opt_time, history['control_weights'], 'g--', label='Control Weight')
        ax2.set_ylabel('Weight', color='r')
        ax2.tick_params(axis='y', labelcolor='r')

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        plt.legend(lines1 + lines2, labels1 + labels2)

        plt.xlabel('Time (s)')

    plt.xlim(0, duration)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
