import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma
from matplotlib.animation import FuncAnimation, PillowWriter  # 导入PillowWriter
import math

plt.rcParams['font.family'] = 'Microsoft YaHei'# 或其他支持特殊字符的字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']

# ---------------------- 1. 分数阶微积分核心函数 ----------------------
def frac_diff(x, dt, order, num_points: int | None = None):
    """分数阶微分计算 (Grünwald-Letnikov 定义)"""
    if num_points is None:
        num_points = len(x)
    n = len(x)
    result = np.zeros_like(x)
    for k in range(n):
        sum_val = 0.0
        coeff = 1.0
        for j in range(k, max(0, k - num_points) - 1, -1):
            # Grünwald-Letnikov 系数, 反向递推计算
            sum_val += coeff * x[j]
            coeff = coeff * (1 - (order + 1) / (k - j + 1))
        result[k] = sum_val / dt ** order
    return result


# ---------------------- 2. 控制器设计 ----------------------
class IntegerPIDController:
    """传统整数阶 PID 控制器"""

    def __init__(self, kp=1.0, ki=0.1, kd=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.last_error = 0.0

    def update(self, error, dt):
        self.integral += error * dt  # 整数阶积分
        derivative = (error - self.last_error) / dt if dt > 0 else 0.0  # 整数阶微分
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.last_error = error
        return output


class FOPIDController:
    """分数阶 PID 控制器"""

    def __init__(self, kp=1.0, ki=0.1, kd=0.05, lambda_=0.9, mu_=0.9):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lambda_ = lambda_  # 积分阶次
        self.mu_ = mu_  # 微分阶次
        self.integral = 0.0
        self.last_error = 0.0
        self.num_points = 20

    def update(self, error, dt, error_history):
        # 分数阶积分 (负阶次微分)
        self.integral = frac_diff(error_history, dt, -self.lambda_, self.num_points)[-1]
        # 分数阶微分
        derivative = frac_diff(error_history, dt, self.mu_, self.num_points)[-1]
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.last_error = error
        return output


# ---------------------- 3. 被控对象（二阶系统） ----------------------
class SecondOrderSystem:
    """模拟机械臂关节的二阶系统"""

    def __init__(self, mass=1.0, damping=0.5, stiffness=0.2):
        self.mass = mass
        self.damping = damping
        self.stiffness = stiffness
        self.position = 0.0  # 角度位置
        self.velocity = 0.0  # 角速度

    def update(self, control_input, dt):
        # 动力学方程: m*a + b*v + k*x = u
        acceleration = (control_input - self.damping * self.velocity - self.stiffness * self.position) / self.mass
        self.velocity += acceleration * dt
        self.position += self.velocity * dt
        return self.position


# ---------------------- 4. 仿真逻辑 ----------------------
def run_simulation():
    dt = 0.05  # 采样时间
    total_time = 40.0  # 总仿真时间
    time_points = np.arange(0, total_time, dt)
    setpoint = np.where(time_points < 5, 0, 1)

    # 初始化控制器
    int_pid = IntegerPIDController(kp=2.0, ki=0.5, kd=0.1)
    fo_pid = FOPIDController(kp=2.0, ki=0.5, kd=0.1, lambda_=0.45, mu_=1.25)
    # fo_pid = FOPIDController(kp=2.0, ki=0.5, kd=0.1, lambda_=1.0, mu_=1.0)

    # 存储结果
    int_positions = []
    fo_positions = []
    error_history = []

    # 分别仿真两种控制器（避免状态干扰）
    # 1. 整数阶PID仿真
    system_int = SecondOrderSystem()
    for t_idx, t in enumerate(time_points):
        error = setpoint[t_idx] - system_int.position
        control = int_pid.update(error, dt)
        pos = system_int.update(control, dt)
        int_positions.append(pos)

    # 2. 分数阶PID仿真
    system_fo = SecondOrderSystem()
    for t_idx, t in enumerate(time_points):
        error = setpoint[t_idx] - system_fo.position
        error_history.append(error)
        control = fo_pid.update(error, dt, np.array(error_history))
        pos = system_fo.update(control, dt)
        fo_positions.append(pos)

    return time_points, setpoint, int_positions, fo_positions


# ---------------------- 5. 可视化（含动画保存） ----------------------
def plot_results(time, setpoint, int_pos, fo_pos):
    plt.figure(figsize=(12, 6))
    plt.plot(time, setpoint, 'k--', label='Target')
    plt.plot(time, int_pos, 'b-', label='PID')
    plt.plot(time, fo_pos, 'r-', label='FOPID')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (Rad)')
    plt.legend()
    plt.grid(True)
    plt.show()


# ---------------------- 主程序 ----------------------
def main():
    time_points, setpoint, int_positions, fo_positions = run_simulation()
    plot_results(time_points, setpoint, int_positions, fo_positions)

if __name__ == "__main__":
    main()
