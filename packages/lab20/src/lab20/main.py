import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import torch
import torch.nn as nn
from torch.optim import Adam

plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['font.sans-serif']=['Microsoft YaHei']

# ================ 1. 压电作动器系统模型 ================
class PiezoSystem:
    def __init__(self, dt=0.001):
        """初始化压电作动器系统（含神经网络迟滞模型）"""
        self.dt = dt
        self.hysteresis_nn = self._create_hysteresis_model()
        self.hysteresis_nn.eval()  # 设置为评估模式

        # 系统参数
        self.m = 1.0  # 质量
        self.k = 100.0  # 刚度
        self.c = 1.0  # 阻尼
        self.kv = 15.0  # 压电作动器电压->作动力增益 (N/V)，原为1.0，力不够（见下）

        # Bouc-Wen 模型参数
        self.h_alpha = 0.7   # 迟滞环宽度系数
        self.h_A, self.h_beta, self.h_gamma = 0.2, 0.1, 0.1
        self.z_h = 0.0       # 迟滞内部状态

        # 状态空间模型
        self.A = np.array([[0, 1], [-self.k / self.m, -self.c / self.m]])
        self.B = np.array([[0], [self.h_alpha * self.kv / self.m]])

        # 离散化
        self.Ad = np.eye(2) + self.A * dt
        self.Bd = self.B * dt

        # 系统状态
        self.x = np.array([[0.0], [0.0]])  # 初始状态
        self.last_voltage = 0.0  # 记录上一时刻电压（用于迟滞模型）

    def _create_hysteresis_model(self):
        """创建神经网络迟滞模型并预训练"""
        model = HysteresisNN()

        # 这里简化为随机权重，实际应使用数据训练
        # 真实场景需收集电压-位移数据训练模型
        return model

    def bouc_wen_hysteresis(self, u):
        du = u - self.last_voltage
        dz = self.h_A * du - self.h_beta * abs(du) * self.z_h - self.h_gamma * du * abs(self.z_h)
        self.z_h = self.z_h + dz
        f = self.h_alpha * self.kv * u + (1 - self.h_alpha) * self.kv * self.z_h
        return f

    def step(self, u):
        """系统一步更新"""
        # 考虑迟滞效应的实际输入
        # input_tensor = torch.tensor([[u, self.last_voltage]], dtype=torch.float32)
        # with torch.no_grad():
        #     u_actual = self.hysteresis_nn(input_tensor).item()
        u_actual = self.bouc_wen_hysteresis(u)

        # 状态更新
        self.x = self.Ad @ self.x + self.Bd * u_actual
        self.last_voltage = u

        # 添加测量噪声
        measurement_noise = 0.01 * np.random.randn(2, 1)
        return self.x + measurement_noise


# ================ 2. 神经网络迟滞模型 ================
class HysteresisNN(nn.Module):
    def __init__(self):
        super(HysteresisNN, self).__init__()
        # 输入：当前电压，上一时刻电压
        # 输出：考虑迟滞效应的实际位移
        self.layers = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.layers(x)


# ================ 3. 模型预测控制器 ================
class ModelPredictiveController:
    def __init__(self, system, Np=20, Nc=10, umax=5.0):
        """初始化MPC控制器"""
        self.system = system
        self.Np = Np
        self.Nc = Nc
        self.umax = umax

        # 权重矩阵
        self.Q = np.diag([100, 10])  # 状态误差权重
        self.R = 0.1  # 控制输入权重

    def solve_mpc(self, x_current, x_ref):
        """求解MPC优化问题"""
        # 定义优化变量
        u = cp.Variable((self.Nc, 1))  # 控制序列
        x = cp.Variable((2, self.Np + 1))  # 状态预测

        # 定义目标函数
        objective = 0
        constraints = []

        # 初始状态约束
        constraints.append(x[:, 0] == x_current.flatten())

        # 构建预测模型和目标函数
        for t in range(self.Np):
            # 状态预测约束
            if t < self.Nc:
                constraints.append(x[:, t + 1] == self.system.Ad @ x[:, t] + self.system.Bd.flatten() * u[t, 0])
            else:
                constraints.append(x[:, t + 1] == self.system.Ad @ x[:, t])

            # 目标函数（使用预测时域内对应的未来参考 x_ref[:, t]）
            objective += cp.quad_form(x[:, t] - x_ref[:, t], self.Q)
            # objective += cp.quad_form(x[:, t] - x_ref.flatten(), self.Q)
            if t < self.Nc:
                objective += self.R * u[t, 0] ** 2

            # 控制约束
            if t < self.Nc:
                constraints.append(cp.abs(u[t, 0]) <= self.umax)

        # 求解优化问题
        prob = cp.Problem(cp.Minimize(objective), constraints)
        prob.solve(solver=cp.ECOS)

        if prob.status == "optimal":
            return u.value[0, 0]
        else:
            return 0.0


def plot_hysteresis_response(system: PiezoSystem):
    freq = 1.0
    amp = 1.0
    cycles = 3.0
    n = int(cycles / freq / system.dt)
    t = np.arange(n) * system.dt
    u = amp * np.sin(2 * np.pi * freq * t)

    y = np.zeros(n)
    system.z_h, system.last_voltage = 0.0, 0.0
    for k in range(n):
        y[k] = system.bouc_wen_hysteresis(u[k]) / system.kv
    system.z_h, system.last_voltage = 0.0, 0.0

    m = t >= t[-1] - 1.0 / freq
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
    ax[0].plot(u[m], y[m], 'b-', lw=0.8, label='迟滞输出 y')
    ax[0].plot(u, u, 'k:', lw=0.8, label='线性增益 y = u')
    ax[0].set_xlabel('控制电压 u (V)')
    ax[0].set_ylabel('迟滞输出 y')
    ax[0].set_title(f'迟滞环（{freq} Hz, {amp} V）')
    ax[0].legend(); ax[0].grid(True)

    ax[1].plot(t, u, 'g--', label='电压 u(t)')
    ax[1].plot(t, y, 'b-', label='迟滞输出 y(t)')
    ax[1].set_xlabel('时间 (s)')
    ax[1].set_title('时域响应')
    ax[1].legend(); ax[1].grid(True)
    fig.tight_layout()
    return fig


# ================ 4. 主控制循环 ================
def main():
    # 初始化系统和控制器
    system = PiezoSystem(dt=0.001)
    controller = ModelPredictiveController(system, Np=20, Nc=10, umax=5.0)

    plot_hysteresis_response(system)
    plt.show()
    exit(-1)

    # 仿真参数
    simulation_time = 1.0
    dt = system.dt
    time_steps = int(simulation_time / dt)

    # 参考轨迹
    t = np.linspace(0, simulation_time, time_steps)
    x_ref = np.zeros((2, time_steps))
    x_ref[0, :] = 0.5 * np.sin(2 * np.pi * 1 * t)  # 位置参考
    x_ref[1, :] = np.pi * np.cos(2 * np.pi * 1 * t)  # 速度参考
    x_ref_pad = np.concatenate([x_ref, x_ref[:, :controller.Np]], axis=1)

    # 记录结果
    x_history = np.zeros((2, time_steps))
    u_history = np.zeros(time_steps)
    x_ref_history = np.zeros((2, time_steps))

    # 主控制循环
    for i in range(time_steps):
        # 当前参考轨迹
        x_ref_current = x_ref[:, i:i + 1]
        x_ref_history[:, i] = x_ref_current.flatten()

        # 应用MPC控制（输入：当前状态 + 预测时域内的未来参考）
        x_ref_window = x_ref_pad[:, i:i + controller.Np]
        u = controller.solve_mpc(system.x, x_ref_window)
        # u = controller.solve_mpc(system.x, x_ref_current)
        u_history[i] = u

        # 更新系统状态
        system.step(u)
        x_history[:, i] = system.x.flatten()

        # 打印进度
        if i % 1000 == 0:
            print(f"完成 {i}/{time_steps} 步")

    # ================ 5. 可视化结果 ================
    plt.figure(figsize=(12, 10))

    # 位置跟踪结果
    plt.subplot(3, 1, 1)
    plt.plot(t, x_ref_history[0, :], 'r-', label='参考位置')
    plt.plot(t, x_history[0, :], 'b-', label='实际位置')
    plt.ylabel('位置 (m)')
    plt.title('位置跟踪结果')
    plt.legend()
    plt.grid(True)

    # 速度跟踪结果
    plt.subplot(3, 1, 2)
    plt.plot(t, x_ref_history[1, :], 'r-', label='参考速度')
    plt.plot(t, x_history[1, :], 'b-', label='实际速度')
    plt.ylabel('速度 (m/s)')
    plt.title('速度跟踪结果')
    plt.legend()
    plt.grid(True)

    # 控制输入
    plt.subplot(3, 1, 3)
    plt.plot(t, u_history, 'g-', label='控制输入')
    plt.xlabel('时间 (s)')
    plt.ylabel('电压 (V)')
    plt.title('控制输入信号')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
