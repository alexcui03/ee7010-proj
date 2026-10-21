import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['mathtext.fontset'] = 'cm'

class PIDController:
    def __init__(self, kp, ki, kd, setpoint):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.prev_error = 0
        self.integral = 0

    def compute(self, current_position):
        error = self.setpoint - current_position
        self.integral += error
        derivative =error - self.prev_error

        output = self.kp * error + self.ki * self.integral + self.kd * derivative

        self.prev_error = error
        return output

def simulate_system(position, control_input):
    noise = np.random.normal(0, 0.1) # random noise
    position += control_input + noise
    return position

# PID Paramters
KP = 0.5
KI = 0.1
KD = 0.2
TARGET = 10

def main():
    pid_controller = PIDController(KP, KI, KD, TARGET)

    time = np.arange(0, 20, 0.01)
    position = 0
    positions = []

    for _ in time:
        control_output = pid_controller.compute(position)
        position = simulate_system(position, control_output)
        positions.append(position)

    # Plot
    plt.plot(time, positions,label='Actual Position')
    plt.axhline(y=TARGET, color='r',linestyle='--',label='Target Position')
    plt.title('PID Controller Simulation')
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()
