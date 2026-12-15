import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg
from scipy.optimize import minimize

plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['font.sans-serif']=['Microsoft YaHei']

class ControlSystem:
    """演示控制系统，包含三种控制算法"""

    def __init__(self):
        # 系统参数
        self.dt = 0.01  # 时间步长
        self.T = 20.0  # 总时间
        self.steps = int(self.T / self.dt)  # 总步数

        # 系统状态空间模型 (质量-弹簧-阻尼系统)
        # x = [位置, 速度]
        # dx/dt = Ax + Bu
        self.A = np.array([[0, 1], [-1, -0.1]])  # 系统矩阵
        self.B = np.array([[0], [1]])  # 控制输入矩阵

        # 离散化系统 (使用欧拉法)
        self.Ad = np.eye(2) + self.A * self.dt
        self.Bd = self.B * self.dt

        # 初始状态
        self.x0 = np.array([10.0, 5.0])

        # 期望状态
        self.xd = np.array([0.0, 0.0])

        # 噪声
        self.noise_std = 0.05  # 测量噪声标准差

    def lqr(self):
        """线性二次调节器 (LQR)"""
        # 定义状态和控制权重矩阵
        Q = np.diag([10, 1])  # 状态误差权重
        R = np.array([[1]])  # 控制输入权重

        # 求解连续时间LQR问题
        P = linalg.solve_continuous_are(self.A, self.B, Q, R)
        K = np.linalg.inv(R) @ self.B.T @ P  # 最优增益矩阵

        # 模拟系统响应
        x_history = np.zeros((self.steps, 2))
        u_history = np.zeros((self.steps, 1))
        x = self.x0.copy()

        for i in range(self.steps):
            x_history[i] = x

            # 计算控制输入
            u = -K @ (x - self.xd)
            u_history[i] = u

            # 更新系统状态
            x = self.Ad @ x + self.Bd @ u + np.random.normal(0, self.noise_std, 2)

        return x_history, u_history, "LQR"

    def mpc(self):
        """模型预测控制 (MPC)"""
        # MPC参数
        N = 20  # 预测时域长度

        # 定义状态和控制权重矩阵
        Q = np.diag([10, 1])  # 状态误差权重
        R = np.array([[1]])  # 控制输入权重

        # 模拟系统响应
        x_history = np.zeros((self.steps, 2))
        u_history = np.zeros((self.steps, 1))
        x = self.x0.copy()

        def objective(u_seq, x_current):
            """MPC优化目标函数"""
            cost = np.array([[0.0]])
            x_pred = x_current.copy().reshape(-1, 1)  # 确保x_pred是列向量

            for i in range(N):
                u = np.array([[u_seq[i]]])  # 确保控制输入是2D数组
                cost += (x_pred - self.xd.reshape(-1, 1)).T @ Q @ (x_pred - self.xd.reshape(-1, 1)) + u.T @ R @ u
                x_pred = self.Ad @ x_pred + self.Bd @ u

            return cost.item()  # 返回标量值

        for i in range(self.steps):
            x_history[i] = x.flatten()  # 确保存储的是一维数组

            # 求解MPC优化问题
            u0 = np.zeros(N)
            bounds = [(None, None)] * N

            result = minimize(
                objective, u0, args=(x,),
                method='L-BFGS-B', bounds=bounds
            )

            u_optimal = result.x[0]
            u_history[i] = [u_optimal]  # 确保控制输入形状正确

            # 更新系统状态
            x = (self.Ad @ x.reshape(-1, 1) + self.Bd @ np.array([[u_optimal]]) +
                 np.random.normal(0, self.noise_std, 2).reshape(-1, 1)).flatten()

        return x_history, u_history, "MPC"

    def smc(self):
        """滑模控制 (SMC)"""
        # SMC参数
        lambda_s = 2.0  # 滑模面参数
        K = 5.0  # 切换增益

        # 模拟系统响应
        x_history = np.zeros((self.steps, 2))
        u_history = np.zeros((self.steps, 1))
        x = self.x0.copy()

        for i in range(self.steps):
            x_history[i] = x.flatten()  # 确保存储的是一维数组

            # 计算误差
            e = x - self.xd

            # 计算滑模面
            s = e[1] + lambda_s * e[0]  # s = 速度误差 + lambda * 位置误差

            # 计算控制输入 (带边界层的SMC)
            phi = 0.2  # 边界层厚度
            if abs(s) <= phi:
                u = -lambda_s * e[0] - self.A[0, 1] * e[1] - self.A[0, 0] * x[0] - (K / phi) * s
            else:
                u = -lambda_s * e[0] - self.A[0, 1] * e[1] - self.A[0, 0] * x[0] - K * np.sign(s)

            u_history[i] = [u]  # 确保控制输入形状正确

            # 更新系统状态，并确保x是一维数组
            x = (self.Ad @ x.reshape(-1, 1) + self.Bd @ np.array([[u]]) +
                 np.random.normal(0, self.noise_std, 2).reshape(-1, 1)).flatten()

        return x_history, u_history, "SMC"

    def simulate_and_plot(self):
        """运行三种控制算法并绘制结果"""
        methods = [self.smc, self.lqr, self.mpc]
        results = []

        for method in methods:
            x_history, u_history, name = method()
            results.append((x_history, u_history, name))

        # 绘制结果
        time = np.arange(0, self.T, self.dt)

        plt.figure(figsize=(15, 10))

        # 绘制位置响应
        plt.subplot(2, 2, 1)
        for x_history, _, name in results:
            plt.plot(time, x_history[:, 0], label=name)
        plt.axhline(y=self.xd[0], color='r', linestyle='--', label='参考位置')
        plt.xlabel('时间 (s)')
        plt.ylabel('位置')
        plt.title('位置响应')
        plt.legend()
        plt.grid(True)

        # 绘制速度响应
        plt.subplot(2, 2, 2)
        for x_history, _, name in results:
            plt.plot(time, x_history[:, 1], label=name)
        plt.axhline(y=self.xd[1], color='r', linestyle='--', label='参考速度')
        plt.xlabel('时间 (s)')
        plt.ylabel('速度')
        plt.title('速度响应')
        plt.legend()
        plt.grid(True)

        # 绘制控制输入
        plt.subplot(2, 2, 3)
        for _, u_history, name in results:
            plt.plot(time, u_history[:, 0], label=name)
        plt.xlabel('时间 (s)')
        plt.ylabel('控制输入')
        plt.title('控制输入')
        plt.legend()
        plt.grid(True)

        # 绘制相图
        plt.subplot(2, 2, 4)
        for x_history, _, name in results:
            plt.plot(x_history[:, 0], x_history[:, 1], label=name)
        plt.scatter(self.xd[0], self.xd[1], color='r', marker='x', s=100, label='目标点')
        plt.xlabel('位置')
        plt.ylabel('速度')
        plt.title('相图')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()


def main():
    system = ControlSystem()
    system.simulate_and_plot()


if __name__ == "__main__":
    main()
