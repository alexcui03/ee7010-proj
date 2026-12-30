import numpy as np
import gym
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
plt.rcParams['font.family']='Microsoft YaHei'#或其他支持特殊字符的字体
plt.rcParams['font.sans-serif']=['Microsoft YaHei']

# 设置随机种子以保证结果可复现
np.random.seed(42)
torch.manual_seed(42)


class Quadrotor:
    """四旋翼飞行器模型"""

    def __init__(self):
        # 物理参数
        self.m = 1.0  # 质量(kg)
        self.g = 9.81  # 重力加速度(m/s^2)
        self.Ixx = 0.0083  # 惯性矩(kg.m^2)
        self.Iyy = 0.0083
        self.Izz = 0.0149
        self.l = 0.25  # 臂长(m)
        self.k = 0.0245  # 力-电机输入转换系数
        self.b = 0.001  # 力矩-电机输入转换系数

        # 状态: [x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot]
        self.state = np.zeros(12)

        # 电机输入限制
        self.u_min = 0
        self.u_max = 1000

        # 故障状态
        # 0: 无故障, 1: 电机1失效, 2: 电机2失效, 3: 电机3失效, 4: 电机4失效
        # 5-8: 对应电机部分失效(50%推力)
        self.fault_state = 0

        # 故障发生时间
        self.fault_time = 0

    def set_fault(self, fault_state, fault_time):
        """设置故障状态和故障发生时间"""
        self.fault_state = fault_state
        self.fault_time = fault_time

    def reset(self):
        """重置系统状态"""
        # 初始位置和姿态有小的随机扰动
        self.state = np.array([
            0.0 + np.random.uniform(-0.1, 0.1),  # x
            0.0 + np.random.uniform(-0.1, 0.1),  # y
            1.0 + np.random.uniform(-0.1, 0.1),  # z
            0.0 + np.random.uniform(-0.05, 0.05),  # phi
            0.0 + np.random.uniform(-0.05, 0.05),  # theta
            0.0 + np.random.uniform(-0.05, 0.05),  # psi
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0  # 速度和角速度初始为0
        ])
        self.fault_state = 0
        self.fault_time = 0
        return self.state.copy()

    def dynamics(self, state, u, t):
        """四旋翼动力学方程"""
        # 确保u是正确的维度
        u = np.array(u).flatten()
        if u.size < 4:
            # 如果u的维度不足，扩展为4维
            u_full = np.zeros(4)
            u_full[:u.size] = u
            u = u_full

        x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot = state

        # 应用故障
        if t >= self.fault_time:
            if self.fault_state == 1:  # 电机1完全失效
                u[0] = 0
            elif self.fault_state == 2:  # 电机2完全失效
                u[1] = 0
            elif self.fault_state == 3:  # 电机3完全失效
                u[2] = 0
            elif self.fault_state == 4:  # 电机4完全失效
                u[3] = 0
            elif self.fault_state == 5:  # 电机1部分失效(50%)
                u[0] *= 0.5
            elif self.fault_state == 6:  # 电机2部分失效(50%)
                u[1] *= 0.5
            elif self.fault_state == 7:  # 电机3部分失效(50%)
                u[2] *= 0.5
            elif self.fault_state == 8:  # 电机4部分失效(50%)
                u[3] *= 0.5

        # 转换电机输入为力和力矩
        F = self.k * np.sum(u)
        tau_phi = self.l * self.k * (u[0] - u[2])
        tau_theta = self.l * self.k * (u[1] - u[3])
        tau_psi = self.b * (u[0] - u[1] + u[2] - u[3])

        # 计算加速度
        x_ddot = (np.cos(phi) * np.sin(theta) * np.cos(psi) + np.sin(phi) * np.sin(psi)) * F / self.m
        y_ddot = (np.cos(phi) * np.sin(theta) * np.sin(psi) - np.sin(phi) * np.cos(psi)) * F / self.m
        z_ddot = -self.g + (np.cos(phi) * np.cos(theta)) * F / self.m

        # 计算角加速度
        phi_ddot = (tau_phi + (self.Iyy - self.Izz) * theta_dot * psi_dot) / self.Ixx
        theta_ddot = (tau_theta + (self.Izz - self.Ixx) * phi_dot * psi_dot) / self.Iyy
        psi_ddot = (tau_psi + (self.Ixx - self.Iyy) * phi_dot * theta_dot) / self.Izz

        return np.array([x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot,
                         x_ddot, y_ddot, z_ddot, phi_ddot, theta_ddot, psi_ddot])

    def step(self, u, dt, t):
        """更新系统状态"""
        # 确保控制输入在限制范围内
        u = np.clip(u, self.u_min, self.u_max)

        # 使用欧拉法更新状态
        state_dot = self.dynamics(self.state, u, t)
        self.state += state_dot * dt

        return self.state.copy()


class QuadrotorEnv(gym.Env):
    """四旋翼故障适应强化学习环境"""

    def __init__(self):
        super(QuadrotorEnv, self).__init__()

        self.quadrotor = Quadrotor()
        self.dt = 0.02  # 时间步长(s)
        self.max_episode_steps = 500  # 最大步数
        self.current_step = 0

        # 目标状态
        self.target_position = np.array([0.0, 0.0, 1.0])  # 目标位置(x,y,z)
        self.target_attitude = np.array([0.0, 0.0, 0.0])  # 目标姿态(phi,theta,psi)

        # 状态空间: [位置误差, 姿态误差, 速度, 角速度, 故障指示器]
        high = np.array([
            np.inf, np.inf, np.inf,  # 位置误差
            np.inf, np.inf, np.inf,  # 姿态误差
            np.inf, np.inf, np.inf,  # 线速度
            np.inf, np.inf, np.inf,  # 角速度
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0  # 故障指示器(8种故障状态)
        ])
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        # 动作空间: 4个电机的控制输入
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

        # 故障配置
        self.fault_types = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 故障类型列表
        self.fault_time_range = [100, 200]  # 故障发生的步数范围

    def reset(self):
        """重置环境"""
        self.current_step = 0
        self.quadrotor.reset()

        # 随机选择故障类型和故障发生时间
        self.fault_type = np.random.choice(self.fault_types)
        self.fault_step = np.random.randint(self.fault_time_range[0], self.fault_time_range[1])
        self.quadrotor.set_fault(self.fault_type, self.fault_step * self.dt)

        # 构建初始状态
        obs = self._get_observation()
        return obs

    def _get_observation(self):
        """获取当前状态"""
        # 系统状态
        state = self.quadrotor.state

        # 计算位置和姿态误差
        pos_error = state[:3] - self.target_position
        att_error = state[3:6] - self.target_attitude

        # 构建故障指示器(one-hot编码)
        fault_indicator = np.zeros(8)
        if self.fault_type > 0:
            fault_indicator[self.fault_type - 1] = 1.0

        # 组合状态
        obs = np.concatenate([pos_error, att_error, state[6:12], fault_indicator])
        return obs

    def step(self, action):
        """执行动作并返回下一状态、奖励和终止标志"""
        # 确保action是正确的维度
        action = np.array(action).flatten()
        if action.size < 4:
            # 如果action维度不足，扩展为4维
            action_full = np.zeros(4)
            action_full[:action.size] = action
            action = action_full

        # 将归一化的动作转换为实际控制输入
        u = action * self.quadrotor.u_max

        # 更新系统状态
        self.quadrotor.step(u, self.dt, self.current_step * self.dt)
        self.current_step += 1

        # 获取新状态
        obs = self._get_observation()

        # 计算奖励
        reward = self._calculate_reward(obs, action)

        # 检查是否终止
        done = self._check_done()

        # 构建信息字典
        info = {
            'fault_type': self.fault_type,
            'fault_step': self.fault_step,
            'position': self.quadrotor.state[:3],
            'attitude': self.quadrotor.state[3:6]
        }

        return obs, reward, done, info

    def _calculate_reward(self, obs, action):
        """计算奖励函数"""
        # 提取位置和姿态误差
        pos_error = obs[:3]
        att_error = obs[3:6]

        # 计算位置和姿态误差的平方和
        pos_error_norm = np.linalg.norm(pos_error)
        att_error_norm = np.linalg.norm(att_error)

        # 计算控制输入的范数(惩罚过大的控制)
        action_norm = np.linalg.norm(action)

        # 计算生存奖励(保持飞行)
        survival_reward = 0.1

        # 计算总奖励
        reward = -5.0 * pos_error_norm - 2.0 * att_error_norm - 0.1 * action_norm + survival_reward

        # 如果发生故障，根据故障后的表现给予额外奖励
        if self.current_step >= self.fault_step:
            # 故障后恢复得越好，奖励越高
            recovery_bonus = 10.0 / (1.0 + pos_error_norm + att_error_norm)
            reward += recovery_bonus

            # 如果姿态误差过大，给予额外惩罚
            if att_error_norm > 0.5:
                reward -= 5.0

        # 如果坠毁(高度低于0.2m)，给予大额负奖励
        if self.quadrotor.state[2] < 0.2:
            reward -= 100.0

        return reward

    def _check_done(self):
        """检查是否终止"""
        # 达到最大步数
        if self.current_step >= self.max_episode_steps:
            return True

        # 坠毁(高度低于0.2m)
        if self.quadrotor.state[2] < 0.2:
            return True

        # 姿态角过大(超过30度)
        if np.abs(self.quadrotor.state[3]) > np.radians(30) or \
                np.abs(self.quadrotor.state[4]) > np.radians(30) or \
                np.abs(self.quadrotor.state[5]) > np.radians(30):
            return True

        return False


class PPO:
    """PPO算法实现"""

    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = []
        self.rewards = []  # 初始化奖励列表

    def select_action(self, state):
        """选择动作"""
        state = torch.FloatTensor(state)
        action_mean, action_std = self.policy(state)
        dist = Normal(action_mean, action_std)
        action = dist.sample()

        # 计算并保存动作对数概率
        action_logprob = dist.log_prob(action).sum()

        # 保存到记忆中
        self.memory.append((state, action, action_logprob))

        # 将动作限制在有效范围内，并确保输出为numpy数组
        action = torch.clamp(action, 0.0, 1.0).detach().numpy()

        # 确保动作是4维数组
        if action.size < 4:
            action_full = np.zeros(4)
            action_full[:action.size] = action
            action = action_full

        return action  # 返回完整的4维动作数组

    def update(self):
        """更新策略网络"""
        if not self.memory or not self.rewards:  # 检查奖励列表是否存在
            return

        # 从记忆中提取数据
        states, actions, old_action_logprobs = zip(*self.memory)
        states = torch.stack(states)
        actions = torch.stack(actions)
        old_action_logprobs = torch.stack(old_action_logprobs)

        # 计算回报
        rewards = []
        discounted_reward = 0
        for reward in reversed(self.rewards):
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        rewards = torch.FloatTensor(rewards)

        # 标准化回报
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # 优化策略
        for _ in range(5):  # 多轮优化
            # 获取当前策略的动作分布
            action_means, action_stds = self.policy(states)

            # 确保动作维度一致
            if actions.dim() > 2:
                # 如果动作张量维度超过2，压缩多余维度
                actions = actions.reshape(actions.shape[0], -1)

            # 处理动作维度不匹配的情况
            if action_means.shape[1] != actions.shape[1]:
                # 调整动作维度以匹配当前策略输出
                if actions.shape[1] < action_means.shape[1]:
                    # 如果收集的动作维度小于当前策略输出维度
                    # 创建新的动作张量并复制原有数据
                    new_actions = torch.zeros(actions.shape[0], action_means.shape[1])
                    new_actions[:, :actions.shape[1]] = actions
                    actions = new_actions
                else:
                    # 如果收集的动作维度大于当前策略输出维度
                    # 截断动作张量
                    actions = actions[:, :action_means.shape[1]]

            # 计算当前策略下动作的对数概率
            dist = Normal(action_means, action_stds)

            # 计算每个动作维度的对数概率并求和
            action_logprobs = dist.log_prob(actions).sum(dim=1)

            # 确保新旧对数概率维度一致
            if action_logprobs.shape != old_action_logprobs.shape:
                # 调整旧对数概率维度以匹配新的对数概率
                if action_logprobs.numel() == old_action_logprobs.numel():
                    old_action_logprobs = old_action_logprobs.view(action_logprobs.shape)
                else:
                    # 如果元素数量不同，尝试调整形状
                    old_action_logprobs = old_action_logprobs.squeeze()
                    if old_action_logprobs.shape != action_logprobs.shape:
                        # 如果仍然不匹配，取平均值
                        old_action_logprobs = old_action_logprobs.mean().expand_as(action_logprobs)

            # 计算概率比
            ratio = torch.exp(action_logprobs - old_action_logprobs.detach())

            # 计算目标函数
            surr1 = ratio * rewards
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * rewards
            loss = -torch.min(surr1, surr2).mean()

            # 优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # 清空记忆
        self.memory = []
        self.rewards = []


class PolicyNetwork(nn.Module):
    """策略网络"""

    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()

        # 确保动作维度正确
        if action_dim != 4:
            print(f"警告: 动作维度应为4，但接收到{action_dim}。将强制设置为4。")
            action_dim = 4

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim),
            nn.Sigmoid()  # 确保动作在[0,1]范围内
        )

        # 动作标准差(可学习参数)
        self.action_std = nn.Parameter(torch.ones(1, action_dim) * 0.5)

    def forward(self, state):
        action_mean = self.actor(state)
        action_std = F.softplus(self.action_std)  # 确保标准差为正
        return action_mean, action_std


def train_ppo(env, total_episodes=1000):
    """训练PPO智能体"""
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    ppo = PPO(state_dim, action_dim)
    rewards_history = []

    for episode in range(total_episodes):
        state = env.reset()
        episode_reward = 0

        while True:
            # 选择动作
            action = ppo.select_action(state)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 保存奖励
            ppo.rewards.append(reward)

            # 更新状态
            state = next_state
            episode_reward += reward

            if done:
                # 更新策略
                ppo.update()

                # 记录奖励
                rewards_history.append(episode_reward)

                # 打印进度
                if (episode + 1) % 10 == 0:
                    print(f"Episode {episode + 1}/{total_episodes}, Avg Reward: {np.mean(rewards_history[-10:]):.2f}")

                break

    # 保存模型
    torch.save(ppo.policy.state_dict(), 'quadrotor_ppo_policy.pth')

    # 绘制训练曲线
    plt.figure(figsize=(10, 6))
    plt.plot(rewards_history)
    plt.title('Training Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.savefig('training_rewards.png')
    plt.close()

    return ppo


def evaluate_ppo(env, ppo, num_episodes=5, render=True):
    """评估PPO智能体性能"""
    # 加载训练好的模型
    ppo.policy.load_state_dict(torch.load('quadrotor_ppo_policy.pth'))
    ppo.policy.eval()

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        states_history = [state.copy()]

        print(f"评估第 {episode + 1}/{num_episodes} 次测试，故障类型: {env.fault_type}")

        while True:
            # 选择动作(不探索)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state)
                action_mean, _ = ppo.policy(state_tensor)
                action = action_mean.numpy()

            # 确保评估时的动作也是4维
            if action.size < 4:
                action_full = np.zeros(4)
                action_full[:action.size] = action
                action = action_full

            # 执行动作
            next_state, reward, done, info = env.step(action)
            states_history.append(next_state.copy())

            # 更新状态
            state = next_state
            episode_reward += reward

            if done:
                print(f"测试 {episode + 1} 完成，总奖励: {episode_reward:.2f}")
                print(f"最终位置: [{info['position'][0]:.2f}, {info['position'][1]:.2f}, {info['position'][2]:.2f}]")
                print(
                    f"最终姿态: [{np.degrees(info['attitude'][0]):.2f}°, {np.degrees(info['attitude'][1]):.2f}°, {np.degrees(info['attitude'][2]):.2f}°]")

                if render:
                    visualize_quadrotor(states_history, env.fault_type, env.fault_step)

                break


def visualize_quadrotor(states_history, fault_type, fault_step):
    """可视化四旋翼飞行过程"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'四旋翼故障适应演示 - 故障类型: {fault_type}')

    # 绘制目标位置
    ax.plot(0, 0, 'go', markersize=10, label='目标位置')

    # 初始化四旋翼图形
    arm_length = 0.25
    quadrotor = ax.plot([], [], 'b-', lw=3)[0]
    motor1 = ax.plot([], [], 'ro', markersize=8)[0]
    motor2 = ax.plot([], [], 'go', markersize=8)[0]
    motor3 = ax.plot([], [], 'bo', markersize=8)[0]
    motor4 = ax.plot([], [], 'mo', markersize=8)[0]
    trajectory = ax.plot([], [], 'k-', alpha=0.5)[0]

    # 故障状态文本
    fault_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    def init():
        quadrotor.set_data([], [])
        motor1.set_data([], [])
        motor2.set_data([], [])
        motor3.set_data([], [])
        motor4.set_data([], [])
        trajectory.set_data([], [])
        fault_text.set_text('')
        return quadrotor, motor1, motor2, motor3, motor4, trajectory, fault_text

    def update(frame):
        # 提取状态
        state = states_history[frame]
        x, y, _, phi, theta, _ = state[:6]

        # 计算四旋翼在世界坐标系中的位置
        c_phi = np.cos(phi)
        s_phi = np.sin(phi)
        c_theta = np.cos(theta)
        s_theta = np.sin(theta)

        # 四旋翼四个电机在机体坐标系中的位置
        arms = np.array([
            [arm_length, 0],  # 电机1
            [0, arm_length],  # 电机2
            [-arm_length, 0],  # 电机3
            [0, -arm_length]  # 电机4
        ])

        # 旋转矩阵(简化为2D)
        R = np.array([
            [c_theta * c_phi, -s_phi],
            [s_phi, c_phi]
        ])

        # 转换到世界坐标系
        motors_world = np.zeros((4, 2))
        for i in range(4):
            motors_world[i] = np.dot(R, arms[i]) + np.array([x, y])

        # 更新四旋翼图形
        x_data = [motors_world[0, 0], motors_world[2, 0], motors_world[1, 0], motors_world[3, 0], motors_world[0, 0]]
        y_data = [motors_world[0, 1], motors_world[2, 1], motors_world[1, 1], motors_world[3, 1], motors_world[0, 1]]

        quadrotor.set_data(x_data, y_data)
        motor1.set_data([motors_world[0, 0]], [motors_world[0, 1]])
        motor2.set_data([motors_world[1, 0]], [motors_world[1, 1]])
        motor3.set_data([motors_world[2, 0]], [motors_world[2, 1]])
        motor4.set_data([motors_world[3, 0]], [motors_world[3, 1]])

        # 更新轨迹
        traj_x = [state[0] for state in states_history[:frame + 1]]
        traj_y = [state[1] for state in states_history[:frame + 1]]
        trajectory.set_data(traj_x, traj_y)

        # 更新故障状态文本
        if frame >= fault_step:
            fault_text.set_text(f'故障已发生: 类型 {fault_type}')
        else:
            fault_text.set_text('正常飞行')

        return quadrotor, motor1, motor2, motor3, motor4, trajectory, fault_text

    # 创建动画
    ani = FuncAnimation(fig, update, frames=len(states_history),
                        init_func=init, blit=True, interval=50)

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 保存动画
    try:
        ani.save(f'quadrotor_fault_{fault_type}.gif', writer='pillow', fps=20)
        print("动画保存成功")
    except Exception as e:
        print(f"保存动画时出错: {e}")


def main():
    # 创建环境
    env = QuadrotorEnv()

    # 训练模型(如果已有训练好的模型，可以跳过)
    ppo = train_ppo(env, total_episodes=500)

    # 评估模型
    ppo = PPO(env.observation_space.shape[0], env.action_space.shape[0])
    evaluate_ppo(env, ppo, num_episodes=3, render=True)


if __name__ == "__main__":
    main()
