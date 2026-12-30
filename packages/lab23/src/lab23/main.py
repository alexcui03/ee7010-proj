import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from typing import Callable
import os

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
        self.dt = 0.01

    def forward(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """计算系统的下一状态"""
        x, dx = state

        # 非线性动力学方程（简化的单关节机器人模型）
        ddx = (control - self.b * dx - self.m * self.g * np.sin(x)) / self.m

        next_x = x + dx * self.dt
        next_dx = dx + ddx * self.dt

        return np.array([next_x, next_dx])

    def forward_torch(self, state: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        x = state[:, 0:1]
        dx = state[:, 1:2]

        ddx = (control - self.b * dx - self.m * self.g * torch.sin(x)) / self.m

        next_x = x + dx * self.dt
        next_dx = dx + ddx * self.dt

        return torch.cat([next_x, next_dx], dim=-1)

    def feedforward(self, state: np.ndarray, target: np.ndarray) -> float:
        x, dx = state
        target_ddx = target[2]
        return self.b * dx + self.m * self.g * np.sin(x) + self.m * target_ddx

    def feedforward_torch(self, state: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = state[:, 0:1]
        dx = state[:, 1:2]
        target_ddx = target[:, 2:3]
        return self.b * dx + self.m * self.g * torch.sin(x) + self.m * target_ddx


class LyapunovDNN(nn.Module):
    """李雅普诺夫深度神经网络控制器"""

    def __init__(self, state_dim: int = 2, control_dim: int = 1):
        super(LyapunovDNN, self).__init__()

        # 反馈控制器网络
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
            nn.Linear(64, 1)
        )

        # 误差二次项的对角正定矩阵
        p = torch.ones(state_dim)
        if state_dim >= 2: p[1:] = 0.1
        self.register_buffer("p", p)

    def get_control(self, error: torch.Tensor):
        return self.control_net(error)

    def get_lyapunov(self, error: torch.Tensor):
        zero_input = torch.zeros_like(error)
        residual = self.lyapunov_net(error) - self.lyapunov_net(zero_input)
        quadratic = torch.sum((error ** 2 * self.p), dim=1, keepdim=True)
        return quadratic + residual ** 2

    def forward(self, error: torch.Tensor):
        return self.get_control(error), self.get_lyapunov(error)

    def compute_lyapunov_derivative(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        dt: float
    ):
        """计算李雅普诺夫函数的导数（数值近似）"""
        lyapunov = self.get_lyapunov(state)
        lyapunov_next = self.get_lyapunov(next_state)
        return (lyapunov_next - lyapunov) / dt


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

    for step in range(steps):
        t = step * dynamics.dt
        target = target_trajectory(t)
        error = state - target[:2]

        # 将误差作为控制器输入
        error_tensor = torch.tensor(error, dtype=torch.float32).unsqueeze(0)

        # 获取反馈控制残差（不计算梯度）
        with torch.no_grad():
            control_feedback, lyapunov = controller(error_tensor)
            control_feedback = control_feedback.item()
            lyapunov = lyapunov.item()

        # 前馈抵消系统非线性与参考加速度
        control = dynamics.feedforward(state, target) + control_feedback

        # 应用控制并获取下一状态
        next_state = dynamics.forward(state, control)

        # 存储数据
        states.append(next_state)
        controls.append(control_feedback)
        errors.append(error)

        # 打印调试信息
        if step % 100 == 0:
            print(f"Step {step}, t={t:.2f}: State={state}, Target={target[:2]}, "
                  f"Error={error}, Control={control}, V={lyapunov}")

        state = next_state

    # 将控制列表转换为numpy数组
    controls = np.array(controls).reshape(-1, 1)

    return np.array(states), controls, np.array(errors)


def train_controller(
    controller: LyapunovDNN,
    dynamics: DynamicsModel,
    target_trajectory: Callable[[float], np.ndarray],
    epochs: int = 200,
    batch_size: int = 64,
    time_horizon: float = 1.0
):
    """训练李雅普诺夫深度网络控制器"""
    optimizer = optim.Adam(controller.parameters(), lr=0.001)

    print("Generating training data...")
    errors = []
    targets = []
    next_targets = []

    # 构造训练数据
    for _ in range(5000):
        t = np.random.uniform(0.0, time_horizon)
        target = target_trajectory(t)
        next_target = target_trajectory(t + dynamics.dt)

        error = np.array([
            np.random.uniform(-1, 1),
            np.random.uniform(-4, 4),
        ])

        errors.append(error)
        targets.append(target)
        next_targets.append(next_target)

    errors = torch.tensor(np.array(errors), dtype=torch.float32)
    targets = torch.tensor(np.array(targets), dtype=torch.float32)
    next_targets = torch.tensor(np.array(next_targets), dtype=torch.float32)

    # 创建数据加载器
    dataset = TensorDataset(errors, targets, next_targets)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print("Training controller...")
    # 训练循环
    loss_history = []
    for epoch in range(epochs):
        total_loss = 0
        stability_loss_sum = 0
        tracking_loss_sum = 0
        control_loss_sum = 0

        batch_errors: torch.Tensor
        batch_targets: torch.Tensor
        batch_next_targets: torch.Tensor
        for batch_errors, batch_targets, batch_next_targets in dataloader:
            optimizer.zero_grad()

            states = batch_targets[:, :2] + batch_errors

            control_feedback, lyapunov = controller(batch_errors)
            control_feedforward = dynamics.feedforward_torch(states, batch_targets)
            controls_pred = control_feedforward + control_feedback

            next_states = dynamics.forward_torch(states, controls_pred)
            next_errors = next_states - batch_next_targets[:, :2]

            # 计算李雅普诺夫导数
            lyapunov_dt = controller.compute_lyapunov_derivative(batch_errors, next_errors, dynamics.dt)

            # 李雅普诺夫稳定性约束
            alpha = 1.0
            stability_loss = torch.mean(torch.relu(lyapunov_dt + alpha * lyapunov))

            # 跟踪误差损失
            k_tracking = 1.0
            tracking_loss = 0.0
            forward_steps = 10
            roll_errors = next_errors
            for _ in range(forward_steps):
                control_feedback = controller.get_control(roll_errors)
                roll_errors = torch.cat([
                    roll_errors[:, 0:1] + roll_errors[:, 1:2] * dynamics.dt,
                    roll_errors[:, 1:2] + control_feedback * dynamics.dt / dynamics.m
                ], dim=1)
                tracking_loss += torch.mean(roll_errors[:, 0:1].pow(2))
            tracking_loss = k_tracking * tracking_loss / forward_steps

            # 控制量约束
            k_control = 2e-4
            control_loss = k_control * torch.mean(torch.norm(control_feedback, dim=1) ** 2)

            # 总损失
            loss = stability_loss + tracking_loss + control_loss

            # 反向传播
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            stability_loss_sum += stability_loss.item()
            tracking_loss_sum += tracking_loss.item()
            control_loss_sum += control_loss.item()

        loss_history += [total_loss / len(dataloader)]
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Total Loss: {total_loss / len(dataloader):.6f}, "
                  f"Stability Loss: {stability_loss_sum / len(dataloader):.6f}, "
                  f"Tracking Loss: {tracking_loss_sum / len(dataloader):.6f}, "
                  f"Control Loss: {control_loss_sum / len(dataloader):.6f}")

    return controller, np.array(loss_history)


def evaluate_controller(
    controller: LyapunovDNN,
    dynamics: DynamicsModel,
    target_trajectory: Callable[[float], np.ndarray],
    initial_state: np.ndarray,
    steps: int = 500
):
    """评估控制器性能"""
    states, controls, errors = generate_trajectory(
        dynamics, controller, initial_state, target_trajectory, steps
    )

    # 计算平均跟踪误差
    mean_error = np.mean(np.linalg.norm(errors, axis=1))
    print(f"Mean Tracking Error: {mean_error:.6f}")

    # 计算李雅普诺夫函数值序列
    lyapunov_values = []
    for error in errors:
        state_tensor = torch.tensor(error, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _, lyapunov = controller(state_tensor)
            lyapunov_values.append(lyapunov.item())

    return states, controls, errors, lyapunov_values


def main():
    model_path = 'model_weights.pth'
    train_required = True
    train_required = False

    # 初始化模型
    dynamics = DynamicsModel()
    controller = LyapunovDNN(state_dim=2, control_dim=1)

    # 加载模型
    train_required = train_required or not os.path.isfile(model_path)
    if not train_required:
        state_dict = torch.load(model_path, weights_only=True)
        controller.load_state_dict(state_dict)

    # 定义目标轨迹：[位置, 速度, 加速度]
    k = 0.5
    w = 2 * np.pi
    def target_trajectory(t, p = 1):
        xd = k * np.sin(w * t)
        vd = w * k * np.cos(w * t)
        ad = -w * w * k * np.sin(w * t)
        return np.array([xd, vd * p, ad * p * p])

    def test_trajectory(t):
        # return target_trajectory(t)
        if t < 1.25: return target_trajectory(t)
        if t < 2.5: return target_trajectory(2 * (t - 1.125), 2)
        if t < 3: return np.array([-k, 0, 0])
        if t < 3.5: return np.array([k, 0, 0])
        return np.array([0, 0, 0])

    if train_required:
        # 训练控制器
        target_period = 2 * np.pi / w
        controller.train()
        controller, loss_history = train_controller(
            controller,
            dynamics,
            target_trajectory,
            time_horizon=target_period,
            epochs=200
        )

        torch.save(controller.state_dict(), model_path)

        # Loss
        plt.figure()
        plt.plot(loss_history)
        plt.ylabel('Loss')
        plt.savefig('loss.png')

    # 评估控制器
    initial_state = np.array([0.0, 0.0])
    print("Evaluating controller...")
    controller.eval()
    states, controls, errors, lyapunov_values = evaluate_controller(
        controller, dynamics, test_trajectory, initial_state
    )

    # 可视化结果
    time = np.arange(len(states)) * dynamics.dt
    target_values = np.array([test_trajectory(t) for t in time])

    plt.figure(figsize=(18, 15))

    # 绘制状态轨迹
    plt.subplot(4, 1, 1)
    plt.plot(time, states[:, 0], 'b-', label='Actual Position')
    plt.plot(time, target_values[:, 0], 'r--', label='Target Position')
    plt.legend()
    plt.title('System Trajectory Tracking')
    plt.ylabel('Position')

    # 绘制速度轨迹
    plt.subplot(4, 1, 2)
    plt.plot(time, states[:, 1], 'g-', label='Actual Velocity')
    plt.plot(time, target_values[:, 1], 'm--', label='Target Velocity')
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
    plt.plot(time[:len(lyapunov_values)], lyapunov_values, 'r-', label='Lyapunov Function V(x)')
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
