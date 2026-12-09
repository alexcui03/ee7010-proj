import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

PTH_FILE = 'ppo_pid_policy.pth'
TEST_TARGET = -0.3

# ---------------------- 1. 环境建模：机械臂关节系统 ----------------------
class ArmJointEnv:
    """机械臂关节控制环境，继承OpenAI Gym接口风格"""

    def __init__(self, dt=0.01, max_episode_steps=1600):
        # 系统参数（二阶系统）
        self.mass = 1.0  # 转动惯量
        self.damping = 0.5  # 阻尼系数
        self.stiffness = 0.2  # 弹性系数

        # 状态与动作空间
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        # 状态：[位置误差, 误差变化率, 位置, 速度, 上一步控制输出]
        self.state_dim = 5
        self.action_dim = 3  # [Kp, Ki, Kd]

        # PID参数限制
        self.kp_range = [0.1, 10.0]
        self.ki_range = [0.0, 5.0]
        self.kd_range = [0.0, 2.0]

        # 初始化系统状态
        self.reset()

    def reset(self, target_position: float | None = None):
        """重置环境，返回初始状态"""
        self.position = 0.0  # 关节位置（弧度）
        self.velocity = 0.0  # 关节速度
        self.last_position = 0.0
        self.last_error = 0.0
        self.last_control = 0.0
        self.current_step = 0

        # 生成随机目标位置（-1.5~1.5弧度）
        if target_position is None:
            self.target_position = np.random.uniform(-1.5, 1.5)
        else:
            self.target_position = target_position

        # 初始状态
        error = self.target_position - self.position
        error_rate = (error - self.last_error) / self.dt
        return np.array([error, error_rate, self.position, self.velocity, self.last_control])

    def step(self, action):
        """执行动作，返回下一状态、奖励和终止标志"""
        # 解析动作：PID参数
        kp = self._scale_action(action[0], self.kp_range)
        ki = self._scale_action(action[1], self.ki_range)
        kd = self._scale_action(action[2], self.kd_range)

        # 计算当前误差
        error = self.target_position - self.position
        error_rate = (error - self.last_error) / self.dt

        # PID控制计算
        integral = self.last_error * self.dt
        control = kp * error + ki * integral + kd * error_rate

        # 执行控制，更新系统状态
        acceleration = (control - self.damping * self.velocity - self.stiffness * self.position) / self.mass
        self.last_position = self.position
        self.velocity += acceleration * self.dt
        self.position += self.velocity * self.dt

        # 记录历史
        self.last_error = error
        self.last_control = control
        self.current_step += 1

        # 计算奖励（基于强化学习公式）
        reward = self._calculate_reward(error, control)

        # 判断是否终止
        done = self.current_step >= self.max_episode_steps

        # 下一状态
        next_state = np.array([error, error_rate, self.position, self.velocity, control])

        return next_state, reward, done, {"kp": kp, "ki": ki, "kd": kd}

    def _scale_action(self, action, range_):
        """将神经网络输出的[-1,1]动作映射到实际参数范围"""
        return (action + 1) / 2 * (range_[1] - range_[0]) + range_[0]

    def _calculate_reward(self, error, control):
        """简化奖励：优先惩罚误差，弱化其他项"""
        w1 = 1.0  # 误差权重（主导项）
        w2 = 0.05  # 控制量权重（次要，避免控制量过大）
        # 核心：惩罚误差（误差越小，奖励越高）
        reward = -w1 * abs(error)
        # 次要：轻微惩罚过大的控制量（避免震荡）
        if abs(control) > 5.0:  # 控制量超过阈值时才惩罚
            reward -= w2 * abs(control)

        # 误差很小时给予额外奖励（鼓励收敛）
        if abs(error) < 0.1:
            reward += 0.2
        return reward


# ---------------------- 2. 强化学习算法：PPO ----------------------
class PolicyNetwork(nn.Module):
    """策略网络（Actor）：输出PID参数"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.log_std_layer = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        mean = torch.tanh(self.mean_layer(x))  # 限制在[-1,1]
        log_std = torch.clamp(self.log_std_layer(x), -20, 2)  # 限制标准差范围
        std = log_std.exp()
        return mean, std

    def get_action(self, state):
        state = torch.FloatTensor(state)
        mean, std = self.forward(state)
        dist = Normal(mean, std)
        action = dist.sample()
        return action.detach().numpy()

    def evaluate(self, state, action):
        mean, std = self.forward(state)
        dist = Normal(mean, std)
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action_logprobs, entropy


class ValueNetwork(nn.Module):
    """价值网络（Critic）：评估状态价值"""

    def __init__(self, state_dim, hidden_dim=128):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        value = self.value(x)
        return value


class PPO:
    """近端策略优化算法"""

    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.95, eps_clip=0.1):
        self.gamma = gamma
        self.eps_clip = eps_clip

        self.policy = PolicyNetwork(state_dim, action_dim)
        self.value = ValueNetwork(state_dim)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = optim.Adam(self.value.parameters(), lr=lr)

    def update(self, states, actions, rewards, next_states, dones):
        # 转换为张量
        states = torch.FloatTensor(np.array(states))  # 新增：先转numpy数组
        actions = torch.FloatTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))

        # 计算优势估计
        with torch.no_grad():
            values = self.value(states).squeeze()
            next_values = self.value(next_states).squeeze()

        returns = []
        advantages = []
        R = 0
        for i in reversed(range(len(rewards))):
            R = rewards[i] + self.gamma * R * (1 - dones[i])
            returns.insert(0, R)

            advantage = R - values[i]
            advantages.insert(0, advantage)

        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)

        # 优化策略
        old_action_logprobs, _ = self.policy.evaluate(states, actions)
        old_action_logprobs = old_action_logprobs.detach()

        for _ in range(5):  # 多次迭代优化
            action_logprobs, entropy = self.policy.evaluate(states, actions)
            ratio = torch.exp(action_logprobs - old_action_logprobs)

            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy.mean()

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()

        # 优化价值函数
        for _ in range(5):
            values = self.value(states).squeeze()
            value_loss = ((values - returns) ** 2).mean()

            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()


# ---------------------- 3. 训练与评估 ----------------------
def train_ppo_agent(env: ArmJointEnv, total_episodes=1000):
    """训练PPO智能体"""
    state_dim = env.state_dim
    action_dim = env.action_dim
    agent = PPO(state_dim, action_dim)

    rewards_history = []
    best_reward = -float('inf')

    for episode in range(total_episodes):
        state = env.reset()
        done = False
        episode_reward = 0
        states, actions, rewards, next_states, dones = [], [], [], [], []

        while not done:
            action = agent.policy.get_action(state)
            next_state, reward, done, info = env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

            state = next_state
            episode_reward += reward

        # 更新策略
        agent.update(states, actions, rewards, next_states, dones)

        rewards_history.append(episode_reward)

        # 打印训练进度
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards_history[-10:])
            print(f"Episode {episode + 1}/{total_episodes}, Avg Reward: {avg_reward:.2f}")

            # 保存最佳模型
            if avg_reward > best_reward:
                best_reward = avg_reward
                torch.save(agent.policy.state_dict(), PTH_FILE)

    print("训练完成!")
    return agent, rewards_history


def evaluate_fixed_pid(env: ArmJointEnv, kp=2.0, ki=0.5, kd=0.1, episodes=5):
    """评估固定参数PID控制器"""
    rewards = []
    trajectories = []

    for _ in range(episodes):
        state = env.reset(target_position=TEST_TARGET)
        done = False
        episode_reward = 0
        trajectory = []

        while not done:
            error = state[0]
            error_rate = state[1]

            # 固定参数PID控制
            integral = error * env.dt
            control = kp * error + ki * integral + kd * error_rate

            # 执行控制
            next_state, reward, done, info = env.step([kp, ki, kd])

            state = next_state
            episode_reward += reward
            trajectory.append({
                'position': state[2],
                'target': env.target_position,
                'control': control,
                'kp': kp,
                'ki': ki,
                'kd': kd
            })

        rewards.append(episode_reward)
        trajectories.append(trajectory)

    print(f"固定PID平均奖励: {np.mean(rewards):.2f}")
    return trajectories


def evaluate_rl_pid(env: ArmJointEnv, agent, episodes=5):
    """评估RL调参的PID控制器"""
    rewards = []
    trajectories = []

    for _ in range(episodes):
        state = env.reset(target_position=TEST_TARGET)
        done = False
        episode_reward = 0
        trajectory = []

        while not done:
            # 获取RL智能体选择的PID参数
            action = agent.policy.get_action(state)
            kp = env._scale_action(action[0], env.kp_range)
            ki = env._scale_action(action[1], env.ki_range)
            kd = env._scale_action(action[2], env.kd_range)

            # 执行控制
            next_state, reward, done, info = env.step(action)

            state = next_state
            episode_reward += reward
            trajectory.append({
                'position': state[2],
                'target': env.target_position,
                'control': state[4],
                'kp': kp,
                'ki': ki,
                'kd': kd
            })

        rewards.append(episode_reward)
        trajectories.append(trajectory)

    print(f"RL调参PID平均奖励: {np.mean(rewards):.2f}")
    return trajectories


# ---------------------- 4. 可视化 ----------------------
def plot_training_rewards(rewards_history):
    """绘制训练过程中的奖励变化"""
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, label='Episode Reward')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Training Rewards')
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_trajectories(fixed_pid_traj, rl_pid_traj, episode_idx=0):
    """对比固定PID和RL调参PID的轨迹"""

    # 位置跟踪对比
    plt.figure(figsize=(10, 5))
    plt.plot([data['position'] for data in rl_pid_traj[episode_idx]], 'r-', label='RL-PID')
    plt.plot([data['position'] for data in fixed_pid_traj[episode_idx]], 'b-', label='PID')
    plt.plot([data['target'] for data in fixed_pid_traj[episode_idx]], 'k--', label='Target')
    plt.xlabel('Time Step')
    plt.ylabel('Position (Rad)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # PID参数变化
    plt.figure(figsize=(10, 5))
    plt.plot([data['kp'] for data in fixed_pid_traj[episode_idx]], 'b-', label='Kp')
    plt.plot([data['ki'] for data in fixed_pid_traj[episode_idx]], 'g--', label='Ki')
    plt.plot([data['kd'] for data in fixed_pid_traj[episode_idx]], 'r-.', label='Kd')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot([data['kp'] for data in rl_pid_traj[episode_idx]], 'b-', label='Kp')
    plt.plot([data['ki'] for data in rl_pid_traj[episode_idx]], 'g--', label='Ki')
    plt.plot([data['kd'] for data in rl_pid_traj[episode_idx]], 'r-.', label='Kd')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()


# ---------------------- 主程序 ----------------------
def main():
    # 创建环境
    env = ArmJointEnv(dt=0.01, max_episode_steps=1500)

    # 训练智能体（如果已有模型，可跳过）
    train_agent = not os.path.isfile(PTH_FILE)
    # train_agent = True  # 设置为True将重新训练
    if train_agent:
        agent, rewards = train_ppo_agent(env, total_episodes=500)
        plot_training_rewards(rewards)
    else:
        # 加载预训练模型
        agent = PPO(env.state_dim, env.action_dim)
        agent.policy.load_state_dict(torch.load(PTH_FILE))

    # 评估控制器
    fixed_pid_traj = evaluate_fixed_pid(env, kp=2.0, ki=0.5, kd=0.1)
    rl_pid_traj = evaluate_rl_pid(env, agent)

    plot_trajectories(fixed_pid_traj, rl_pid_traj)

if __name__ == "__main__":
    main()
