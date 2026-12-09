import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from typing import List

class PIDController:
    """传统PID控制器"""

    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.last_error = 0
        self.integral = 0

    def update(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.last_error) / dt if dt > 0 else 0
        output = (self.kp * error + self.ki * self.integral + self.kd * derivative)
        self.last_error = error
        return output


class FuzzyPIDController:
    """模糊自适应PID控制器"""

    def __init__(self, kp_range, ki_range, kd_range):
        self.error = ctrl.Antecedent(np.linspace(-10, 10, 101), 'error')
        self.error_rate = ctrl.Antecedent(np.linspace(-10, 10, 101), 'error_rate')

        self.delta_kp = ctrl.Consequent(np.linspace(-1, 1, 101), 'delta_kp')
        self.delta_ki = ctrl.Consequent(np.linspace(-0.1, 0.1, 101), 'delta_ki')
        self.delta_kd = ctrl.Consequent(np.linspace(-0.5, 0.5, 101), 'delta_kd')

        for var in [self.error, self.error_rate]:
            var['NB'] = fuzz.trimf(var.universe, [-10, -10, -5])
            var['NM'] = fuzz.trimf(var.universe, [-10, -5, 0])
            var['ZE'] = fuzz.trimf(var.universe, [-5, 0, 5])
            var['PM'] = fuzz.trimf(var.universe, [0, 5, 10])
            var['PB'] = fuzz.trimf(var.universe, [5, 10, 10])

        for var in [self.delta_kp, self.delta_ki, self.delta_kd]:
            var['NB'] = fuzz.trimf(var.universe, [
                var.universe[0],
                var.universe[0],
                var.universe[len(var.universe) // 2 - 1]
            ])
            var['NM'] = fuzz.trimf(var.universe, [
                var.universe[0],
                var.universe[len(var.universe) // 4],
                var.universe[len(var.universe) // 2 - 1]
            ])
            var['ZE'] = fuzz.trimf(var.universe, [
                var.universe[len(var.universe) // 4],
                var.universe[len(var.universe) // 2],
                var.universe[3 * len(var.universe) // 4]
            ])
            var['PM'] = fuzz.trimf(var.universe, [
                var.universe[len(var.universe) // 2],
                var.universe[3 * len(var.universe) // 4],
                var.universe[-1]
            ])
            var['PB'] = fuzz.trimf(var.universe, [
                var.universe[len(var.universe) // 2],
                var.universe[-1],
                var.universe[-1]
            ])

        # rules table indexed by error, error_rate
        kp_rules_table = [
            ['PB', 'PB', 'PM', 'PM', 'ZE'],
            ['PB', 'PM', 'PM', 'ZE', 'NM'],
            ['PM', 'PM', 'ZE', 'NM', 'NM'],
            ['PM', 'ZE', 'NM', 'NM', 'NB'],
            ['ZE', 'NM', 'NM', 'NB', 'NB']
        ]
        ki_rules_table = [
            ['NB', 'NB', 'NM', 'NM', 'ZE'],
            ['NB', 'NM', 'NM', 'ZE', 'ZE'],
            ['NM', 'NM', 'ZE', 'PM', 'PM'],
            ['ZE', 'ZE', 'PM', 'PM', 'PB'],
            ['ZE', 'PM', 'PM', 'PB', 'PB']
        ]
        kd_rules_table = [
            ['PM', 'NM', 'NB', 'NM', 'PM'],
            ['PM', 'NM', 'NB', 'NM', 'ZE'],
            ['ZE', 'NM', 'NM', 'NM', 'ZE'],
            ['ZE', 'ZE', 'ZE', 'ZE', 'ZE'],
            ['PB', 'PM', 'PB', 'PB', 'PM']
        ]

        self.kp_ctrl = ctrl.ControlSystem(self.build_rules(self.delta_kp, kp_rules_table))
        self.ki_ctrl = ctrl.ControlSystem(self.build_rules(self.delta_ki, ki_rules_table))
        self.kd_ctrl = ctrl.ControlSystem(self.build_rules(self.delta_kd, kd_rules_table))

        self.kp_sim = ctrl.ControlSystemSimulation(self.kp_ctrl)
        self.ki_sim = ctrl.ControlSystemSimulation(self.ki_ctrl)
        self.kd_sim = ctrl.ControlSystemSimulation(self.kd_ctrl)

        self.kp_min, self.kp_max = kp_range
        self.ki_min, self.ki_max = ki_range
        self.kd_min, self.kd_max = kd_range
        self.kp = (kp_range[0] + kp_range[1]) / 2
        self.ki = (ki_range[0] + ki_range[1]) / 2
        self.kd = (kd_range[0] + kd_range[1]) / 2

        self.last_error = 0
        self.integral = 0

        self.delta_kp.view()
        plt.show()
        exit(-1)

    def build_rules(self, consequent: ctrl.Consequent, rules_table: List[List[str]]) -> List[ctrl.Rule]:
        rules_term = ['NB', 'NM', 'ZE', 'PM', 'PB']
        rules = []

        for error_idx, error_label in enumerate(rules_term):
            for error_rate_idx, error_rate_label in enumerate(rules_term):
                consequent_label = rules_table[error_idx][error_rate_idx]
                if consequent_label is None:
                    continue

                rules.append(ctrl.Rule(
                    self.error[error_label] & self.error_rate[error_rate_label],
                    consequent[consequent_label]
                ))

        return rules

    def update(self, error, dt):
        error_rate = (error - self.last_error) / dt if dt > 0 else 0

        self.kp_sim.input['error'] = error
        self.kp_sim.input['error_rate'] = error_rate
        self.kp_sim.compute()
        delta_kp = self.kp_sim.output['delta_kp']

        self.ki_sim.input['error'] = error
        self.ki_sim.input['error_rate'] = error_rate
        self.ki_sim.compute()
        delta_ki = self.ki_sim.output['delta_ki']

        self.kd_sim.input['error'] = error
        self.kd_sim.input['error_rate'] = error_rate
        self.kd_sim.compute()
        delta_kd = self.kd_sim.output['delta_kd']

        self.kp = max(self.kp_min, min(self.kp + delta_kp, self.kp_max))
        self.ki = max(self.ki_min, min(self.ki + delta_ki, self.ki_max))
        self.kd = max(self.kd_min, min(self.kd + delta_kd, self.kd_max))

        self.integral += error * dt
        derivative = error_rate
        output = (self.kp * error + self.ki * self.integral + self.kd * derivative)

        self.last_error = error
        return output, self.kp, self.ki, self.kd


class SecondOrderSystem:
    """二阶系统模拟被控对象（如机械臂关节）"""

    def __init__(self, m=1.0, b=0.5, k=0.2):
        self.m = m
        self.b = b
        self.k = k
        self.position = 0.0
        self.velocity = 0.0

    def update(self, input_signal, dt):
        acceleration = (input_signal - self.b * self.velocity - self.k * self.position) / self.m

        self.velocity += acceleration * dt
        self.position += self.velocity * dt

        return self.position


def run_simulation(setpoint_func, time_span, dt):
    """运行控制系统仿真"""
    pid = PIDController(kp=3.0, ki=0.2, kd=0.5)
    fpid = FuzzyPIDController(kp_range=(0.5, 8.0), ki_range=(0.0, 1.0), kd_range=(0.1, 2.0))
    system_pid = SecondOrderSystem()
    system_fpid = SecondOrderSystem()

    time_points = np.arange(0, time_span, dt)

    pid_positions = []
    fpid_positions = []
    setpoints = []
    pid_params = []
    fpid_params = []

    for t in time_points:
        setpoint = setpoint_func(t)
        setpoints.append(setpoint)

        # PID控制
        error_pid = setpoint - system_pid.position
        control_signal_pid = pid.update(error_pid, dt)
        position_pid = system_pid.update(control_signal_pid, dt)
        pid_positions.append(position_pid)
        pid_params.append((pid.kp, pid.ki, pid.kd))

        # F-PID控制
        error_fpid = setpoint - system_fpid.position
        control_signal_fpid, kp, ki, kd = fpid.update(error_fpid, dt)
        position_fpid = system_fpid.update(control_signal_fpid, dt)
        fpid_positions.append(position_fpid)
        fpid_params.append((kp, ki, kd))

    return time_points, setpoints, pid_positions, fpid_positions, pid_params, fpid_params


def setpoint_function(t):
    """设定值函数（阶跃信号 + 斜坡信号）"""
    if t < 5:
        return 0
    elif t < 20:
        return 10
    elif t < 60:
        return 5
    else:
        return 5 + 0.5 * (t - 60)


def plot_results(time_points, setpoints, pid_positions, fpid_positions, pid_params, fpid_params):
    """绘制仿真结果"""

    # 绘制位置跟踪结果
    plt.figure(figsize=(10, 5))
    plt.plot(time_points, setpoints, 'k--', label='Target')
    plt.plot(time_points, pid_positions, 'b-', label='PID')
    plt.plot(time_points, fpid_positions, 'r-', label='F-PID')
    plt.xlabel('Time (s)')
    plt.ylabel('Position')
    plt.title('PID Control')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 绘制PID参数变化
    plt.figure(figsize=(10, 5))
    plt.plot(time_points, [p[0] for p in pid_params], 'b-', label='PID-Kp')
    plt.plot(time_points, [p[0] for p in fpid_params], 'r-', label='F-PID-Kp')
    plt.plot(time_points, [p[1] for p in pid_params], 'b--', label='PID-Ki')
    plt.plot(time_points, [p[1] for p in fpid_params], 'r--', label='F-PID-Ki')
    plt.plot(time_points, [p[2] for p in pid_params], 'b-.', label='PID-Kd')
    plt.plot(time_points, [p[2] for p in fpid_params], 'r-.', label='F-PID-Kd')
    plt.xlabel('Time (s)')
    plt.ylabel('Value')
    plt.title('PID Coefficient')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    time_points, setpoints, pid_positions, fpid_positions, pid_params, fpid_params = run_simulation(
        setpoint_function,
        time_span=120.0,
        dt=0.05
    )

    plot_results(time_points, setpoints, pid_positions, fpid_positions, pid_params, fpid_params)

if __name__ == '__main__':
    main()
