import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

plt.rcParams['font.family']='Microsoft YaHei'#或其他支持特殊字符的字体
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
# ---------------------- 1. 物理系统模型（运动控制对象） ----------------------
class PhysicalSystem:
    """物理系统：机械臂关节的二阶动力学模型"""

    def __init__(self, mass=1.0, damping=0.5, stiffness=0.2, noise_level=0.05):
        self.mass = mass  # 转动惯量
        self.damping = damping  # 阻尼系数
        self.stiffness = stiffness  # 弹性系数
        self.noise_level = noise_level  # 测量噪声水平

        # 系统状态
        self.position = 0.0  # 关节位置
        self.velocity = 0.0  # 关节速度

    def update(self, control, dt):
        """更新物理系统状态"""
        # 二阶动力学方程：mass * acceleration + damping * velocity + stiffness * position = control
        acceleration = (control - self.damping * self.velocity - self.stiffness * self.position) / self.mass

        # 更新状态
        self.velocity += acceleration * dt
        self.position += self.velocity * dt

        # 添加测量噪声（模拟真实传感器）
        noisy_position = self.position + np.random.normal(0, self.noise_level)
        noisy_velocity = self.velocity + np.random.normal(0, self.noise_level)

        return noisy_position, noisy_velocity

    # 添加重置方法
    def reset(self):
        """重置系统状态到初始值"""
        self.position = 0.0
        self.velocity = 0.0


# ---------------------- 2. 传统PID控制器 ----------------------
class PIDController:
    """传统PID控制器"""

    def __init__(self, kp=0.0, ki=0.0, kd=0.0):
        self.kp = kp  # 比例增益
        self.ki = ki  # 积分增益
        self.kd = kd  # 微分增益

        self.error_sum = 0.0  # 误差积分
        self.last_error = 0.0  # 上一步误差
        self.last_control = 0.0  # 上一步控制输出

    def compute(self, setpoint, current_value, dt):
        """计算PID控制输出"""
        # 计算当前误差
        error = setpoint - current_value

        # 计算误差积分和微分
        self.error_sum += error * dt
        error_derivative = (error - self.last_error) / dt

        # 计算PID输出
        control = (self.kp * error +
                   self.ki * self.error_sum +
                   self.kd * error_derivative)

        # 限制控制输出范围（防止积分饱和）
        control = np.clip(control, -10.0, 10.0)

        # 记录当前误差用于下一次计算
        self.last_error = error
        self.last_control = control

        return control

    def update_parameters(self, kp, ki, kd):
        """更新PID参数"""
        self.kp = kp
        self.ki = ki
        self.kd = kd


# ---------------------- 3. 神经网络PID参数整定器 ----------------------
class NeuralNetworkTuner(nn.Module):
    """神经网络：学习最优PID参数"""

    def __init__(self):
        super(NeuralNetworkTuner, self).__init__()
        # 输入层：误差e, 误差变化率ec, 系统状态（位置、速度）
        # 输出层：PID参数Kp, Ki, Kd
        self.fc1 = nn.Linear(4, 16)  # 输入层到隐藏层1
        self.fc2 = nn.Linear(16, 16)  # 隐藏层1到隐藏层2
        self.fc3 = nn.Linear(16, 3)  # 隐藏层2到输出层

        # 激活函数（限制输出范围）
        self.activation = nn.Tanh()

    def forward(self, x):
        """前向传播"""
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.activation(self.fc3(x))

        # 将输出映射到PID参数范围
        # Kp范围: [0.1, 10.0], Ki范围: [0.0, 5.0], Kd范围: [0.0, 2.0]
        kp = 5.05 * x[:, 0] + 5.05  # [-1,1] → [0.1, 10.0]
        ki = 2.5 * x[:, 1] + 2.5  # [-1,1] → [0.0, 5.0]
        kd = 1.0 * x[:, 2] + 1.0  # [-1,1] → [0.0, 2.0]

        return torch.stack([kp, ki, kd], dim=1)


# ---------------------- 4. 数据生成与训练 ----------------------
def generate_training_data(system, pid, setpoints, dt=0.01, steps_per_setpoint=200):
    """生成训练数据：不同工况下的最优PID参数"""
    training_data = []

    for setpoint in setpoints:
        # 使用Ziegler-Nichols方法计算基准PID参数（简化版）
        # 对于二阶系统，Kp = 0.6 * Ku, Ki = Kp / Tu, Kd = Kp * Tu / 8
        # 这里简化为手动调整的经验参数
        kp_base = 2.0 * (1.0 + abs(setpoint) * 0.5)  # 随目标值增大而增大
        ki_base = 0.5
        kd_base = 0.1 * (1.0 + abs(setpoint) * 0.2)

        # 轻微扰动参数，收集不同参数组合的性能数据
        for _ in range(10):
            # 随机扰动
            kp = kp_base * (1 + np.random.uniform(-0.3, 0.3))
            ki = ki_base * (1 + np.random.uniform(-0.3, 0.3))
            kd = kd_base * (1 + np.random.uniform(-0.3, 0.3))

            # 应用参数并评估性能
            pid.update_parameters(kp, ki, kd)
            system.reset()  # 重置系统状态

            error_sum = 0.0
            states = []

            for step in range(steps_per_setpoint):
                pos, vel = system.position, system.velocity
                error = setpoint - pos
                error_rate = (error - pid.last_error) if step > 0 else 0

                control = pid.compute(setpoint, pos, dt)
                system.update(control, dt)

                error_sum += abs(error)
                states.append([error, error_rate, pos, vel])

            # 计算性能指标（误差越小越好）
            performance = error_sum / steps_per_setpoint

            # 保存训练样本：[状态, 最优参数]
            # 取平均状态作为输入特征
            avg_state = np.mean(states, axis=0)
            training_data.append((avg_state, [kp, ki, kd], performance))

    # 按性能排序，选择最优参数作为标签
    training_data.sort(key=lambda x: x[2])  # 按性能排序

    # 提取前50%的样本作为训练数据
    top_samples = training_data[:len(training_data) // 2]

    # 构建输入输出张量
    # 优化警告：先转换为NumPy数组，再转换为张量
    X = torch.FloatTensor(np.array([sample[0] for sample in top_samples]))
    y = torch.FloatTensor(np.array([sample[1] for sample in top_samples]))

    return X, y


def train_neural_network(X, y, epochs=1000):
    """训练神经网络PID参数整定器"""
    model = NeuralNetworkTuner()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        # 前向传播
        outputs = model(X)
        loss = criterion(outputs, y)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.6f}')

    return model


# ---------------------- 5. 控制系统仿真与评估 ----------------------
def run_simulation(system, pid, setpoint, dt=0.01, steps=2000, use_nn_tuner=None):
    """运行控制系统仿真"""
    system.reset()
    pid.update_parameters(2.0, 0.5, 0.1)  # 初始PID参数

    # 改为使用NumPy数组存储数据
    positions = np.zeros(steps)
    errors = np.zeros(steps)
    controls = np.zeros(steps)
    kp_values = np.zeros(steps)
    ki_values = np.zeros(steps)
    kd_values = np.zeros(steps)

    for step in range(steps):
        pos, vel = system.position, system.velocity
        error = setpoint - pos
        error_rate = (error - pid.last_error) if step > 0 else 0

        # 使用神经网络动态调整PID参数
        if use_nn_tuner is not None:
            state = torch.FloatTensor([[error, error_rate, pos, vel]])
            with torch.no_grad():
                pid_params = use_nn_tuner(state).numpy()[0]
                pid.update_parameters(pid_params[0], pid_params[1], pid_params[2])

        # 记录PID参数
        kp_values[step] = pid.kp
        ki_values[step] = pid.ki
        kd_values[step] = pid.kd

        # 计算控制量并更新系统
        control = pid.compute(setpoint, pos, dt)
        system.update(control, dt)

        # 记录数据
        positions[step] = pos
        errors[step] = error
        controls[step] = control

    return positions, errors, controls, kp_values, ki_values, kd_values


# ---------------------- 6. 可视化与主程序 ----------------------
def visualize_results(positions_nn, errors_nn, controls_nn, kp_nn, ki_nn, kd_nn,
                      positions_pid, errors_pid, controls_pid, setpoint):
    """可视化结果对比：传统PID vs 神经网络辅助PID"""
    time_steps = len(positions_nn)
    time = np.arange(time_steps) * 0.01  # 时间轴

    plt.figure(figsize=(15, 10))

    # 位置跟踪对比
    plt.subplot(2, 2, 1)
    plt.plot(time, positions_nn, 'r-', label='NN-PID')
    plt.plot(time, positions_pid, 'b--', label='传统PID')
    plt.axhline(y=setpoint, color='k', linestyle='--', label='目标位置')
    plt.xlabel('时间 (s)')
    plt.ylabel('位置')
    plt.title('位置跟踪效果对比')
    plt.legend()
    plt.grid(True)

    # 误差对比
    plt.subplot(2, 2, 2)
    plt.plot(time, errors_nn, 'r-', label='NN-PID')
    plt.plot(time, errors_pid, 'b--', label='传统PID')
    plt.axhline(y=0, color='k', linestyle='--')
    plt.xlabel('时间 (s)')
    plt.ylabel('误差')
    plt.title('跟踪误差对比')
    plt.legend()
    plt.grid(True)

    # 控制量对比
    plt.subplot(2, 2, 3)
    plt.plot(time, controls_nn, 'r-', label='NN-PID')
    plt.plot(time, controls_pid, 'b--', label='传统PID')
    plt.xlabel('时间 (s)')
    plt.ylabel('控制量')
    plt.title('控制量对比')
    plt.legend()
    plt.grid(True)

    # PID参数变化（仅神经网络辅助PID）
    plt.subplot(2, 2, 4)
    plt.plot(time, kp_nn, 'r-', label='Kp')
    plt.plot(time, ki_nn, 'g-', label='Ki')
    plt.plot(time, kd_nn, 'b-', label='Kd')
    plt.xlabel('时间 (s)')
    plt.ylabel('参数值')
    plt.title('神经网络辅助PID参数动态调整')
    plt.legend()
    plt.grid(True)

    plt.show()


def main():
    # 创建物理系统
    system = PhysicalSystem(mass=1.0, damping=0.5, stiffness=0.2, noise_level=0.05)

    # 创建PID控制器
    pid = PIDController(kp=2.0, ki=0.5, kd=0.1)

    # 生成训练数据
    print("生成训练数据...")
    setpoints = np.linspace(-1.0, 1.0, 10)  # 不同目标位置
    X, y = generate_training_data(system, pid, setpoints)

    # 训练神经网络
    print("训练神经网络PID参数整定器...")
    nn_tuner = train_neural_network(X, y)

    # 测试控制效果（目标位置变化）
    test_setpoint = 1.0
    print(f"测试控制效果，目标位置: {test_setpoint}")

    # 运行传统PID控制
    positions_pid, errors_pid, controls_pid, _, _, _ = run_simulation(
        system, pid, test_setpoint, use_nn_tuner=None
    )

    # 运行神经网络辅助PID控制
    positions_nn, errors_nn, controls_nn, kp_nn, ki_nn, kd_nn = run_simulation(
        system, pid, test_setpoint, use_nn_tuner=nn_tuner
    )

    # 性能评估
    print("\n性能评估:")
    print(
        f"传统PID - 稳态误差: {np.abs(errors_pid[-100:]).mean():.4f}, 超调量: {max(positions_pid) - test_setpoint if max(positions_pid) > test_setpoint else 0:.4f}")
    print(
        f"NN-PID    - 稳态误差: {np.abs(errors_nn[-100:]).mean():.4f}, 超调量: {max(positions_nn) - test_setpoint if max(positions_nn) > test_setpoint else 0:.4f}")

    # 可视化结果对比
    visualize_results(
        positions_nn, errors_nn, controls_nn, kp_nn, ki_nn, kd_nn,
        positions_pid, errors_pid, controls_pid, test_setpoint
    )

if __name__ == "__main__":
    main()
