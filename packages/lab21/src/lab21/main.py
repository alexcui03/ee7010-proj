import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
plt.rcParams['font.family']='Microsoft YaHei'#或其他支持特殊字符的字体
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
# ================ 1. 系统模型与参数 ================
class FirstOrderLowpassFilter:
    def __init__(self, cutoff_freq, dt):
        self.alpha = 2 * np.pi * cutoff_freq * dt / (1 + 2 * np.pi * cutoff_freq * dt)
        self.output = 0.0

    def update(self, input_signal):
        self.output = self.alpha * input_signal + (1 - self.alpha) * self.output
        return self.output

class PiezoHysteresisModel:
    def __init__(self, n_operators=20, alpha_range=(-10, 10)):
        self.n_operators = n_operators
        self.alphas = np.linspace(alpha_range[0], alpha_range[1], n_operators)
        self.betas = np.linspace(alpha_range[0], alpha_range[1], n_operators)
        self.mu = np.exp(-0.5 * ((self.alphas - self.betas)/2)**2)
        self.operator_states = np.zeros(n_operators)
        self.last_input = 0.0

    def update(self, input_voltage):
        for i in range(self.n_operators):
            if input_voltage >= self.alphas[i]:
                self.operator_states[i] = self.alphas[i]
            elif input_voltage <= self.betas[i]:
                self.operator_states[i] = self.betas[i]
        output_displacement = np.sum(self.mu * self.operator_states) * 1e-9  # 转换为米
        self.last_input = input_voltage
        return output_displacement

class NanopositioningSystem:
    def __init__(self):
        self.m = 0.1       # 质量 (kg)
        self.k = 1e5       # 刚度 (N/m)
        self.c = 50        # 阻尼系数 (N·s/m)
        self.k_piezo = 1e3 # 压电系数 (N/V)

        self.dt = 0.0001   # 采样时间 (s)
        self.T = 1.0       # 总仿真时间 (s)
        self.t = np.arange(0, self.T, self.dt)

        self.x = np.array([0.0, 0.0])  # 初始状态：[位置, 速度]
        self.hysteresis_model = PiezoHysteresisModel()  # 迟滞模型

        self.x_ref_history = np.zeros_like(self.t)
        self.x_history = np.zeros_like(self.t)
        self.u_history = np.zeros_like(self.t)
        self.vibration_history = np.zeros_like(self.t)

    def system_dynamics(self, t, x, u, disturbance):
        pos, vel = x
        pos_piezo = self.hysteresis_model.update(u)  # 迟滞补偿
        acc = (self.k * (pos_piezo - pos) - self.c * vel + disturbance) / self.m
        return [vel, acc]

    def generate_reference(self, t):
        main_trajectory = 50e-9 * np.where(np.floor(2 * t) % 2 == 0, 1, -1)
        vibration = 5e-9 * np.sin(2 * np.pi * 200 * t)
        idx = int(t / self.dt)
        if idx < len(self.t):
            self.x_ref_history[idx] = main_trajectory
            self.vibration_history[idx] = vibration
        return main_trajectory + vibration

# ================ 2. 控制器设计 ================
class SlidingModeController:
    def __init__(self, system):
        self.system = system
        self.dt = system.dt

        self.k = 1000      # 增益
        self.lambda_s = 50 # 滑模面参数
        self.b0 = 1/self.system.m  # 控制增益估计
        self.gamma = 500           # 观测器增益
        self.d_hat = 0.0

        self.u_min = -100.0  # 执行器约束
        self.u_max = 100.0
        self.lowpass_filter = FirstOrderLowpassFilter(1000, self.dt)  # 1kHz滤波

    def compute_control(self, x, x_ref, t):
        pos, vel = x
        pos_ref = x_ref

        e = pos_ref - pos
        edot = -vel

        s = edot + self.lambda_s * e

        idx = int(t / self.dt)
        idx_prev = max(idx - 1, 0)

        disturbance_estimation = self.d_hat
        self.d_hat += self.dt * self.gamma * (
            self.b0 * self.system.k_piezo * self.system.u_history[idx_prev]
            + self.system.k * pos + self.system.c * vel
            - self.system.m * self.system.x_history[idx_prev] / (self.dt**2)
            - disturbance_estimation
        )

        u_equivalent = (self.system.m * (self.lambda_s * edot) + self.system.k * pos + self.system.c * vel - disturbance_estimation) / self.system.k_piezo
        u_switching = -self.k * (s / max(abs(s), 0.01))  # 边界层
        u = u_equivalent + u_switching

        u = np.clip(u, self.u_min, self.u_max)  # 饱和约束
        u_filtered = self.lowpass_filter.update(u)  # 低通滤波
        return u_filtered

# ================ 3. 主仿真函数 ================
def main():
    system = NanopositioningSystem()
    controller = SlidingModeController(system)

    system.x_history[0] = system.x[0]  # 初始化第一个状态

    for i in range(len(system.t) - 1):
        t = system.t[i]
        x = system.x
        x_ref = system.generate_reference(t)

        u = controller.compute_control(x, x_ref, t)
        system.u_history[i] = u

        disturbance = system.vibration_history[i] * 1e6

        sol = solve_ivp(
            lambda t, x: system.system_dynamics(t, x, u, disturbance),
            [0, system.dt], x, method='RK45', dense_output=True
        )
        system.x = sol.y[:, -1]
        if i+1 < len(system.x_history):
            system.x_history[i+1] = system.x[0]

        if i % 10000 == 0:
            print(f"完成 {i}/{len(system.t)} 步")

    # ================ 4. 结果可视化 ================
    plt.figure(figsize=(15, 10))

    plt.subplot(3, 1, 1)
    plt.plot(system.t, system.x_ref_history * 1e9, 'r-', label='参考轨迹 (nm)')
    plt.plot(system.t, system.x_history * 1e9, 'b-', label='实际轨迹 (nm)')
    plt.ylabel('位置 (nm)')
    plt.title('纳米级精密定位轨迹跟踪')
    plt.legend()
    plt.grid(True)

    error = (system.x_history - system.x_ref_history) * 1e12
    plt.subplot(3, 1, 2)
    plt.plot(system.t, error, 'g-')
    plt.ylabel('跟踪误差 (pm)')
    plt.title(f'跟踪误差（平均误差: {np.mean(np.abs(error)):.2f} pm）')
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(system.t, system.u_history, 'm-')
    plt.xlabel('时间 (s)')
    plt.ylabel('控制电压 (V)')
    plt.title('控制输入')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
