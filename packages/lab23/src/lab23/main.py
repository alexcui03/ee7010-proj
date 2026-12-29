import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from typing import Callable

# 设置随机种子以确保可重复性
np.random.seed(42)
torch.manual_seed(42)


class DynamicsModel:
    """模拟的非线性动力学系统（例如机器人关节）"""

    def __init__(self):
        # 系统参数
        self.m = 1.0  # 质量
        self.b = 0.1  # 阻尼系数
        self.g = 9.8  # 重力加速度

    def forward(self, state: np.ndarray | torch.Tensor, control: np.ndarray | torch.Tensor):
        """计算系统的下一状态"""
        # 确保输入是正确的numpy数组或标量
        if isinstance(state, torch.Tensor):
            state = state.detach().numpy().flatten()
        if isinstance(control, torch.Tensor):
            control = control.detach().numpy().flatten()[0]  # 提取标量值

        x, dx = state

        # 非线性动力学方程（简化的单关节机器人模型）
        ddx = (control - self.b * dx - self.m * self.g * np.sin(x)) / self.m

        # 欧拉积分
        dt = 0.01
        next_x = x + dx * dt
        next_dx = dx + ddx * dt

        return np.array([next_x, next_dx])


class LyapunovDNN(nn.Module):
    """李雅普诺夫深度神经网络控制器"""

    def __init__(self, state_dim: int = 2, control_dim: int = 1):
        super(LyapunovDNN, self).__init__()

        # 增强网络表达能力 - 增加层数和神经元数量
        self.control_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, control_dim)
        )

        # 李雅普诺夫函数网络
        self.lyapunov_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softplus()  # 确保V(x)为正定
        )

    def forward(self, state: torch.Tensor):
        # 计算控制输入
        control = self.control_net(state)

        # 计算李雅普诺夫函数值
        V = self.lyapunov_net(state)

        return control, V

    def compute_lyapunov_derivative(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        dt: float = 0.01
    ):
        """计算李雅普诺夫函数的导数（数值近似）"""
        with torch.no_grad():
            V = self.lyapunov_net(state)
            V_next = self.lyapunov_net(next_state)

        # 李雅普诺夫导数的数值近似: dV/dt ≈ (V(x_{t+1}) - V(x_t))/dt
        dV_dt = (V_next - V) / dt
        return dV_dt


def generate_trajectory(
    dynamics: DynamicsModel,
    controller: LyapunovDNN,
    initial_state: np.ndarray,
    target_trajectory: Callable[[float], np.ndarray],
    steps: int = 500
):
    """生成系统轨迹"""
    states = [initial_state]
    controls = []
    errors = []

    state = initial_state

    for t in range(steps):
        # 计算当前目标位置
        target = target_trajectory(t)
        error = state - target

        # 将误差作为控制器输入
        state_tensor = torch.tensor(error, dtype=torch.float32).unsqueeze(0)

        # 获取控制输入（不计算梯度）
        with torch.no_grad():
            control, V = controller(state_tensor)
            control_value = control.item()
            V_value = V.item()

        # 应用控制并获取下一状态
        next_state = dynamics.forward(state, control_value)

        # 存储数据
        states.append(next_state)
        controls.append(control_value)
        errors.append(error)

        # 打印调试信息
        if t % 100 == 0:
            print(f"Step {t}: State={state}, Target={target}, Error={error}, Control={control_value}, V={V_value}")

        state = next_state

    # 将控制列表转换为numpy数组
    controls = np.array(controls).reshape(-1, 1)

    return np.array(states), controls, np.array(errors)


def train_controller(
    controller: LyapunovDNN,
    dynamics: DynamicsModel,
    target_trajectory: Callable[[float], np.ndarray],
    epochs: int = 200,
    batch_size: int = 64
):
    """训练李雅普诺夫深度网络控制器"""
    optimizer = optim.Adam(controller.parameters(), lr=0.001)

    print("Generating training data...")
    # 生成更丰富的训练数据 - 增加采样点
    states = []
    next_states = []
    controls = []

    # 随机初始状态
    for _ in range(5000):  # 增加数据量
        state = np.random.uniform(-2, 2, size=2)  # 扩大状态空间范围
        target = target_trajectory(np.random.randint(0, 100))
        error = state - target

        state_tensor = torch.tensor(error, dtype=torch.float32).unsqueeze(0)

        # 获取控制输入
        control, _ = controller(state_tensor)
        control = control.detach()

        # 应用控制并获取下一状态
        next_state = dynamics.forward(state, control)
        next_target = target_trajectory(np.random.randint(0, 100))
        next_error = next_state - next_target

        states.append(error)
        next_states.append(next_error)
        controls.append(control.numpy().flatten())

    # 转换为PyTorch张量
    states = torch.tensor(np.array(states), dtype=torch.float32)
    next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
    controls = torch.tensor(np.array(controls), dtype=torch.float32)

    # 创建数据加载器
    dataset = TensorDataset(states, next_states, controls)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print("Training controller...")
    # 训练循环 - 增加训练轮数
    for epoch in range(epochs):
        total_loss = 0
        stability_loss_sum = 0
        tracking_loss_sum = 0

        for batch_states, batch_next_states, batch_controls in dataloader:
            optimizer.zero_grad()

            # 前向传播
            controls_pred, V = controller(batch_states)

            # 计算李雅普诺夫导数
            dV_dt = controller.compute_lyapunov_derivative(batch_states, batch_next_states)

            # 李雅普诺夫稳定性约束 - 调整参数
            alpha = 0.5  # 增大稳定性约束权重
            beta = 0.05
            stability_loss = torch.mean(
                torch.relu(dV_dt + alpha * V - beta * torch.norm(controls_pred, dim=1, keepdim=True) ** 2))

            # 跟踪误差损失 - 增大权重
            tracking_loss = 10 * torch.mean(torch.norm(batch_controls - controls_pred, dim=1) ** 2)

            # 总损失 - 平衡稳定性和跟踪性能
            loss = stability_loss + tracking_loss

            # 反向传播
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            stability_loss_sum += stability_loss.item()
            tracking_loss_sum += tracking_loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Total Loss: {total_loss / len(dataloader):.6f}, "
                  f"Stability Loss: {stability_loss_sum / len(dataloader):.6f}, "
                  f"Tracking Loss: {tracking_loss_sum / len(dataloader):.6f}")

    return controller


def evaluate_controller(
    controller: LyapunovDNN,
    dynamics: DynamicsModel,
    target_trajectory: Callable[[float], np.ndarray],
    initial_state: np.ndarray,
    steps: int = 500
):
    """评估控制器性能"""
    states, controls, errors = generate_trajectory(dynamics, controller, initial_state, target_trajectory, steps)

    # 计算平均跟踪误差
    mean_error = np.mean(np.linalg.norm(errors, axis=1))
    print(f"Mean Tracking Error: {mean_error:.6f}")

    # 计算李雅普诺夫函数值序列
    V_values = []
    for error in errors:
        state_tensor = torch.tensor(error, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _, V = controller(state_tensor)
            V_values.append(V.item())

    return states, controls, errors, V_values


def main():
    # 初始化模型
    dynamics = DynamicsModel()
    controller = LyapunovDNN(state_dim=2, control_dim=1)

    # 定义目标轨迹（正弦波）
    def target_trajectory(t):
        return np.array([0.5 * np.sin(0.1 * t), 0.05 * np.cos(0.1 * t)])

    # 训练控制器
    controller = train_controller(controller, dynamics, target_trajectory)

    # 评估控制器
    initial_state = np.array([0.0, 0.0])
    print("Evaluating controller...")
    states, controls, errors, V_values = evaluate_controller(controller, dynamics, target_trajectory, initial_state)

    # 可视化结果
    time = np.arange(len(states)) * 0.01

    plt.figure(figsize=(18, 15))

    # 绘制状态轨迹
    plt.subplot(4, 1, 1)
    plt.plot(time, states[:, 0], 'b-', label='Actual Position')
    plt.plot(time, [target_trajectory(t)[0] for t in range(len(time))], 'r--', label='Target Position')
    plt.legend()
    plt.title('System Trajectory Tracking')
    plt.ylabel('Position')

    # 绘制速度轨迹
    plt.subplot(4, 1, 2)
    plt.plot(time, states[:, 1], 'g-', label='Actual Velocity')
    plt.plot(time, [target_trajectory(t)[1] for t in range(len(time))], 'm--', label='Target Velocity')
    plt.legend()
    plt.title('Velocity Tracking')
    plt.ylabel('Velocity')

    # 绘制控制输入
    plt.subplot(4, 1, 3)
    plt.plot(time[:-1], controls[:, 0], 'c-')
    plt.title('Control Input')
    plt.ylabel('Control Signal')

    # 绘制跟踪误差和李雅普诺夫函数值
    plt.subplot(4, 1, 4)
    plt.plot(time[:len(errors)], [np.linalg.norm(err) for err in errors], 'b-', label='Tracking Error')
    plt.plot(time[:len(V_values)], V_values, 'r-', label='Lyapunov Function V(x)')
    plt.legend()
    plt.title('Tracking Error and Lyapunov Function')
    plt.xlabel('Time (s)')
    plt.ylabel('Value')

    plt.tight_layout()
    plt.savefig('lyapunov_dnn_control_result.png')
    plt.show()

    print("Trajectory tracking completed and visualized.")


if __name__ == "__main__":
    main()
