import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from control import StateSpace, sample_system

plt.rcParams['font.family']='Microsoft YaHei'#或其他支持特殊字符的字体
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
# ================ 1. 系统模型与参数 ================
class AircraftModel:
    def __init__(self):
        # 机翼简化动力学参数（两自由度模型：弯曲+扭转）
        self.m = 1000  # 质量 (kg)
        self.I = 2000  # 转动惯量 (kg·m²)
        self.k_b = 5e5  # 弯曲刚度 (N/m)
        self.k_t = 1e6  # 扭转刚度 (N·m/rad)
        self.c_b = 2000  # 弯曲阻尼 (N·s/m)
        self.c_t = 3000  # 扭转阻尼 (N·m·s/rad)

        # 作动器位置与效率
        self.a_b = 0.8  # 弯曲作动器效率
        self.a_t = 0.6  # 扭转作动器效率

        # 采样时间和仿真时间
        self.dt = 0.01  # 采样时间 (s)
        self.T = 10.0  # 总仿真时间 (s)
        self.t = np.arange(0, self.T, self.dt)

        # 状态向量：[弯曲位移, 弯曲速度, 扭转角度, 扭转角速度]
        self.x = np.zeros(4)  # 初始化为一维数组(4,)

        # 记录数据
        self.x_history = np.zeros((len(self.t), 4))
        self.u_history = np.zeros_like(self.t)
        self.dist_history = np.zeros_like(self.t)

        # 构建状态空间模型
        self._build_state_space_model()

    def _build_state_space_model(self):
        """构建飞行器振动的状态空间模型"""
        # 系统矩阵
        A = np.array([
            [0, 1, 0, 0],
            [-self.k_b / self.m, -self.c_b / self.m, 0, 0],
            [0, 0, 0, 1],
            [0, 0, -self.k_t / self.I, -self.c_t / self.I]
        ])

        # 输入矩阵（控制输入）
        B = np.array([
            [0],
            [self.a_b / self.m],
            [0],
            [self.a_t / self.I]
        ])

        # 输出矩阵（测量弯曲位移和扭转角度）
        C = np.array([
            [1, 0, 0, 0],  # 测量弯曲位移
            [0, 0, 1, 0]  # 测量扭转角度
        ])

        # 扰动矩阵（假设扰动作用于弯曲加速度）
        D = np.array([[0], [1 / self.m], [0], [0]])

        # 离散化（使用sample_system替代StateSpace.sample）
        sys = StateSpace(A, np.hstack((B, D)), C, np.zeros((2, 2)))
        sys_d = sample_system(sys, self.dt, method='zoh')

        # 确保矩阵维度正确
        self.A_d = np.array(sys_d.A)
        self.B_d = np.array(sys_d.B[:, 0:1])  # 控制输入部分
        self.E_d = np.array(sys_d.B[:, 1:2])  # 扰动输入部分
        self.C_d = np.array(sys_d.C)

    def generate_disturbance(self, t):
        """生成模拟气动扰动（阵风）"""
        # 低频阵风 + 随机高频噪声
        base_gust = 50 * np.sin(2 * np.pi * 0.5 * t)  # 0.5Hz 主导频率
        random_noise = 20 * np.random.randn()
        return base_gust + random_noise

    def update(self, u, t):
        """更新系统状态"""
        disturbance = self.generate_disturbance(t)

        # 状态更新（使用列向量运算，确保维度一致）
        x_col = self.x.reshape(-1, 1)  # 转换为列向量(4,1)
        u_col = np.array([[u]])
        disturbance_col = np.array([[disturbance]])

        x_next = self.A_d @ x_col + self.B_d @ u_col + self.E_d @ disturbance_col

        # 更新状态（转回一维数组）
        self.x = x_next.flatten()

        # 记录数据
        idx = int(t / self.dt)
        self.x_history[idx, :] = self.x
        self.u_history[idx] = u
        self.dist_history[idx] = disturbance

        return self.x.copy()


# ================ 2. 控制器设计 ================
class MPCController:
    def __init__(self, system, N=10):
        """模型预测控制器"""
        self.system = system
        self.N = N  # 预测时域长度

        # 构建LQR控制器（用于MPC的滚动优化）
        Q = np.diag([100, 1, 100, 1])  # 状态误差权重
        R = 0.1  # 控制输入权重

        # 使用scipy求解离散LQR（替代control.lqr）
        from scipy import linalg
        P = linalg.solve_discrete_are(self.system.A_d, self.system.B_d, Q, R)
        self.K_lqr = np.linalg.inv(self.system.B_d.T @ P @ self.system.B_d + R) @ (
                    self.system.B_d.T @ P @ self.system.A_d)

        # 约束条件
        self.u_min = -500  # 最小控制力 (N)
        self.u_max = 500  # 最大控制力 (N)

    def compute_control(self, x_est, t):
        """基于当前状态估计计算控制输入"""
        # 简化的MPC实现：使用LQR控制律，但加入约束处理
        u_unconstrained = -self.K_lqr @ x_est

        # 施加控制约束并返回标量值
        u_constrained = np.clip(u_unconstrained.item(), self.u_min, self.u_max)
        return u_constrained


# ================ 3. 状态估计器（卡尔曼滤波） ================
class KalmanFilter:
    def __init__(self, system):
        """卡尔曼滤波器用于状态估计"""
        self.system = system

        # 过程噪声协方差
        self.Q = np.diag([0.01, 0.1, 0.01, 0.1])

        # 测量噪声协方差
        self.R = np.diag([0.1, 0.1])

        # 初始状态估计和协方差
        self.x_hat = np.zeros((4, 1))  # 明确为(4,1)列向量
        self.P = np.eye(4)

    def update(self, z, u, disturbance_est):
        """执行卡尔曼滤波更新"""
        # 预测步骤
        x_hat_minus = self.system.A_d @ self.x_hat + self.system.B_d @ np.array([[u]]) + self.system.E_d @ np.array(
            [[disturbance_est]])
        P_minus = self.system.A_d @ self.P @ self.system.A_d.T + self.Q

        # 更新步骤
        y = z - self.system.C_d @ x_hat_minus
        S = self.system.C_d @ P_minus @ self.system.C_d.T + self.R
        K = P_minus @ self.system.C_d.T @ np.linalg.inv(S)

        self.x_hat = x_hat_minus + K @ y
        self.P = (np.eye(4) - K @ self.system.C_d) @ P_minus

        return self.x_hat.copy()


# ================ 4. 主仿真函数 ================
def main():
    # 初始化系统、控制器和估计器
    aircraft = AircraftModel()
    controller = MPCController(aircraft)
    estimator = KalmanFilter(aircraft)

    # 主控制循环
    for i in range(len(aircraft.t) - 1):
        t = aircraft.t[i]

        # 获取测量值（添加噪声模拟传感器误差）
        z = aircraft.C_d @ aircraft.x.reshape(-1, 1)
        z_noise = z + np.array([[np.random.normal(0, 0.05)], [np.random.normal(0, 0.01)]])

        # 状态估计（使用上一时刻的控制输入和当前测量）
        x_est = estimator.update(z_noise, aircraft.u_history[i], aircraft.dist_history[i])

        # 计算控制输入
        u = controller.compute_control(x_est, t)

        # 更新系统状态
        aircraft.update(u, t)

        # 打印进度
        if i % 100 == 0:
            print(f"完成 {i}/{len(aircraft.t)} 步")

    # ================ 5. 结果可视化 ================
    plt.figure(figsize=(15, 10))

    # 弯曲位移响应
    plt.subplot(3, 1, 1)
    plt.plot(aircraft.t, aircraft.x_history[:, 0], 'b-', label='弯曲位移 (m)')
    plt.ylabel('弯曲位移 (m)')
    plt.title('机翼弯曲振动响应')
    plt.legend()
    plt.grid(True)

    # 扭转角度响应
    plt.subplot(3, 1, 2)
    plt.plot(aircraft.t, aircraft.x_history[:, 2] * 180 / np.pi, 'r-', label='扭转角度 (度)')
    plt.ylabel('扭转角度 (度)')
    plt.title('机翼扭转振动响应')
    plt.legend()
    plt.grid(True)

    # 控制输入和扰动
    plt.subplot(3, 1, 3)
    plt.plot(aircraft.t, aircraft.u_history, 'g-', label='控制力 (N)')
    plt.plot(aircraft.t, aircraft.dist_history, 'm--', label='气动扰动 (N)')
    plt.xlabel('时间 (s)')
    plt.ylabel('力 (N)')
    plt.title('控制输入与外部扰动')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
