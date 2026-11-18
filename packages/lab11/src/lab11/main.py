import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from typing import Callable

class Model:
    def __init__(self) -> None:
        self.motor_count = 4
        self.mass = 1.0
        self.gravity = 9.8
        self.damping = 0.1

        self.fault_time = 10.0
        self.fault_motors = [2]
        self.fault_severity = 0.5

        self.arm_length = 0.2

    def system_dynamics(self, t: float, state: np.ndarray, motor_inputs: np.ndarray):
        # state = [p_x, p_y, p_z, v_x, v_y, v_z]

        dx_dt = np.zeros_like(state)
        dx_dt[0 : 3] = state[3 : 6]

        force = np.zeros(3)
        for i in range(self.motor_count):
            thrust = motor_inputs[i]

            # check fault
            if self.check_fault_status(t, i):
                thrust *= self.fault_severity

            if i == 0 or i == 2:
                force[0] += thrust * self.arm_length
            else:
                force[1] += thrust * self.arm_length

        force[2] -= self.mass * self.gravity

        force -= self.damping * state[3 : 6]

        dx_dt[3 : 6] = force / self.mass

        return dx_dt

    def fault_tolerant_allocation(self, control_demand: np.ndarray, fault_status: list[bool]):
        alloc_matrix = np.array([
            [1, 0, -1, 0],
            [0, 1, 0, -1],
            [1, 1, 1, 1]
        ])

        fault_mask = np.ones(self.motor_count)
        for i in range(self.motor_count):
            if fault_status[i]:
                fault_mask[i] = self.fault_severity
        masked_alloc_matrix = alloc_matrix * fault_mask

        try:
            alloc_pinv = np.linalg.pinv(masked_alloc_matrix)
            motor_inputs = np.clip(alloc_pinv @ control_demand, 0, 1)
            return motor_inputs
        except np.linalg.LinAlgError:
            return np.ones(self.motor_count) * 0.5

    def check_fault_status(self, t: float, motor: int):
        return t >= self.fault_time and motor in self.fault_motors
        # return False

    def all_fault_status(self, t: float):
        status = [self.check_fault_status(t, motor) for motor in range(self.motor_count)]
        return status

class PIDController:
    def __init__(self, dimension: int, kp: float, ki: float, kd: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.prev_error = np.zeros(dimension)
        self.error_sum = np.zeros(dimension)

    def step(self, error: np.ndarray, dt: float):
        self.error_sum += error * dt
        result = self.kp * error + self.ki * self.error_sum + self.kd * (error - self.prev_error) / dt
        self.prev_error = error
        return result

class Controller:
    def __init__(self, model: Model, target_velocity_callback: Callable[[float], np.ndarray]):
        self.model = model
        self.target_velocity_callback = target_velocity_callback

    def simulation(self, duration: float = 30, dt: float = 0.1):
        state = np.zeros(6)

        history: dict[str, list] = {
            'time': [0],
            'state': [state.copy()],
            'ref': [self.target_velocity_callback(0)],
            'input': [np.zeros(self.model.motor_count)],
            'fault': [np.zeros(self.model.motor_count)]
        }

        pid_controller = PIDController(3, 10.0, 5.0, 2.0)
        # pid_controller = PIDController(3, 10.0, 0.0, 0.0)

        for t in np.arange(dt, duration + dt, dt):
            current_position = state[0 : 3]
            current_velocity = state[3 : 6]

            target_velocity = self.target_velocity_callback(t)
            error = target_velocity - current_velocity

            pid_result = pid_controller.step(error, dt)
            print(pid_result)

            fault_status = self.model.all_fault_status(t)
            motor_inputs = self.model.fault_tolerant_allocation(pid_result, fault_status)

            result = solve_ivp(
                lambda t, y: self.model.system_dynamics(t, y, motor_inputs),
                [t - dt, t],
                state,
                method='RK45'
            )
            state = result.y[:, -1]

            history['time'].append(t)
            history['ref'].append(target_velocity)
            history['state'].append(state.copy())
            history['input'].append(motor_inputs)
            history['fault'].append(fault_status)

        return {
            'time': np.array(history['time']),
            'state': np.array(history['state']),
            'ref': np.array(history['ref']),
            'input': np.array(history['input']),
            'fault': np.array(history['fault'])
        }

def target_velocity_callback(t: float):
    if t < 10:
        return np.array([2.0, 0.0, 0.0])
    elif t < 20:
        return np.array([0.0, 2.0, 0.0])
    else:
        return np.array([2.0, 2.0, 0.0])

def main():
    duration = 30.0
    dt = 0.01

    model = Model()
    controller = Controller(model, target_velocity_callback)
    result = controller.simulation(duration, dt)

    plt.figure(figsize=(15, 15))

    # 1. Velocity
    plt.subplot(4, 1, 1)
    plt.plot(result['time'], result['ref'][:, 0], 'r--', label='Ref VX')
    plt.plot(result['time'], result['state'][:, 3], 'r-', label='Actual VX')
    plt.plot(result['time'], result['ref'][:, 1], 'g--', label='Ref VY')
    plt.plot(result['time'], result['state'][:, 4], 'g-', label='Actual VY')
    plt.axvline(x=model.fault_time, color='k', linestyle='--', label='Fault')

    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(True)

    # 2. Position
    plt.subplot(4, 1, 2)
    plt.plot(result['state'][:, 0], result['state'][:, 1], 'b-')
    plt.axvline(x=result['state'][int(model.fault_time / dt), 0], color='k', linestyle='--')
    plt.axhline(y=result['state'][int(model.fault_time / dt), 1], color='k', linestyle='--')

    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.grid(True)

    # 3. Motor Input
    plt.subplot(4, 1, 3)
    colors = ['r', 'g', 'b', 'm']
    for i in range(model.motor_count):
        plt.plot(result['time'], result['input'][:, i], colors[i], label=f'Motor {i}')
    plt.axvline(x=model.fault_time, color='k', linestyle='--')
    plt.ylabel('Motor Input')
    plt.legend()
    plt.grid(True)

    # 4. Fault Status
    plt.subplot(4, 1, 4)
    for i in range(model.motor_count):
        plt.plot(result['time'], result['fault'][:, i] * (model.motor_count - i), colors[i], label=f'Motor {i} Fault')

    plt.axvline(x=model.fault_time, color='k', linestyle='--')
    plt.yticks([])
    plt.xlabel('Time (s)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
