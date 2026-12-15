import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler
import tensorflow as tf
import time
plt.rcParams['font.family'] = 'Microsoft YaHei'# 或其他支持特殊字符的字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# 设置随机种子以确保可重复性
np.random.seed(42)
tf.random.set_seed(42)

# 系统参数
dt = 0.01  # 采样时间(s)
sim_time = 30.0  # 仿真时间(s)
time_steps = int(sim_time / dt)

# 神经网络参数
hidden_units = 64
learning_rate = 0.001
batch_size = 64
epochs = 5
update_freq = 50  # 神经网络更新频率

# 系统动力学 (非线性、时变系统)
def system_dynamics(x, u, disturbance, t):
    """
    非线性时变系统动力学
    x: 状态 [位置, 速度, 加速度]
    u: 控制输入 (力)
    disturbance: 外部扰动
    t: 当前时间
    """
    # 时变参数
    mass = 10.0 + 2.0 * np.sin(t / 5)  # 质量在8-12kg之间变化
    friction = 0.5 + 0.1 * np.sin(t / 10)  # 摩擦系数变化

    # 非线性阻尼项
    nonlinear_damping = 0.01 * x[1] ** 2 * np.sign(x[1])

    # 系统动态方程: m*a = u - friction*v - nonlinear_damping + disturbance
    acceleration = (u - friction * x[1] - nonlinear_damping + disturbance) / mass

    # 状态更新 (使用RK4方法提高精度)
    k1_v = acceleration
    k1_p = x[1]

    k2_v = (u - friction * (x[1] + dt / 2 * k1_v) -
            0.01 * (x[1] + dt / 2 * k1_v) ** 2 * np.sign(x[1] + dt / 2 * k1_v) + disturbance) / mass
    k2_p = x[1] + dt / 2 * k1_v

    k3_v = (u - friction * (x[1] + dt / 2 * k2_v) -
            0.01 * (x[1] + dt / 2 * k2_v) ** 2 * np.sign(x[1] + dt / 2 * k2_v) + disturbance) / mass
    k3_p = x[1] + dt / 2 * k2_v

    k4_v = (u - friction * (x[1] + dt * k3_v) -
            0.01 * (x[1] + dt * k3_v) ** 2 * np.sign(x[1] + dt * k3_v) + disturbance) / mass
    k4_p = x[1] + dt * k3_v

    x_next = np.zeros_like(x)
    x_next[0] = x[0] + dt / 6 * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)  # 位置更新
    x_next[1] = x[1] + dt / 6 * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)  # 速度更新
    x_next[2] = acceleration  # 加速度

    return x_next


# 自适应PID控制器
class AdaptivePIDController:
    def __init__(self, kp=10.0, ki=0.1, kd=1.0, tau=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.error_sum = 0
        self.last_error = 0
        self.last_derivative = 0
        self.tau = tau  # 低通滤波器时间常数

    def update(self, setpoint, current_value, dt):
        error = setpoint - current_value

        # 比例项
        p_term = self.kp * error

        # 积分项 (带抗积分饱和)
        self.error_sum += error * dt
        i_term = self.ki * self.error_sum

        # 微分项 (带低通滤波)
        derivative = (error - self.last_error) / dt
        filtered_derivative = (self.tau * self.last_derivative + dt * derivative) / (self.tau + dt)
        self.last_derivative = filtered_derivative
        d_term = self.kd * filtered_derivative

        self.last_error = error

        # 控制输出
        output = p_term + i_term + d_term
        return output

    def set_gains(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd


# 扰动估计神经网络
def create_estimator(input_dim=4):
    """
    创建扰动估计神经网络
    输入: [速度, 加速度, 控制输入, 时间]
    输出: 估计的扰动
    """
    model = Sequential([
        Dense(hidden_units, activation='relu', input_shape=(input_dim,)),
        Dropout(0.1),  # 防止过拟合
        Dense(hidden_units, activation='relu'),
        Dropout(0.1),
        Dense(hidden_units, activation='relu'),
        Dense(1)  # 估计的扰动
    ])

    # 自适应学习率
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse')
    return model


# 学习率调度函数
def lr_scheduler(epoch, lr):
    if epoch > 10:
        return lr * 0.95
    return lr


# 生成复杂扰动信号
def generate_disturbance(time_steps, dt):
    """生成包含多种扰动的复合信号"""
    t = np.arange(time_steps) * dt

    # 基础扰动
    disturbance = np.zeros(time_steps)

    # 1. 阶跃扰动
    disturbance[500:1000] = 5.0  # 在t=5s-10s施加5N的扰动
    disturbance[1500:2000] = -8.0  # 在t=15s-20s施加-8N的扰动

    # 2. 正弦扰动
    disturbance += 3.0 * np.sin(t / 2)

    # 3. 随机脉冲扰动
    pulse_indices = np.random.choice(time_steps, 20)
    for idx in pulse_indices:
        disturbance[idx:idx + 50] += np.random.uniform(-10, 10)

    # 4. 时变摩擦扰动
    friction_disturbance = 0.5 * np.sin(t / 3) * np.sign(t - 15)
    disturbance += friction_disturbance

    return disturbance


# 参考轨迹生成器
def generate_reference_trajectory(time_steps, dt):
    """生成复杂的参考速度轨迹"""
    t = np.arange(time_steps) * dt
    ref = np.zeros(time_steps)

    # 分段轨迹
    for i in range(time_steps):
        if t[i] < 5:
            ref[i] = 2.0 * (t[i] / 5)  # 加速到2m/s
        elif t[i] < 10:
            ref[i] = 2.0 + 1.0 * np.sin((t[i] - 5) * np.pi / 2.5)  # 正弦波动
        elif t[i] < 15:
            ref[i] = 3.0 - 2.0 * ((t[i] - 10) / 5)  # 减速到1m/s
        elif t[i] < 20:
            ref[i] = 1.0 + 0.5 * np.sin((t[i] - 15) * np.pi)  # 低频波动
        else:
            ref[i] = 1.5 + 0.3 * np.sin((t[i] - 20) * 2 * np.pi)  # 高频波动

    return ref


# 主仿真函数
def run_simulation():
    # 初始化
    x = np.array([0.0, 0.0, 0.0])  # 初始状态 [位置, 速度, 加速度]
    pid = AdaptivePIDController(kp=30.0, ki=2.0, kd=10.0)
    disturbance_estimator = create_estimator()

    # 生成参考轨迹和扰动
    speed_ref = generate_reference_trajectory(time_steps, dt)
    disturbance = generate_disturbance(time_steps, dt)

    # 数据存储
    states = np.zeros((time_steps + 1, 3))  # [位置, 速度, 加速度]
    controls = np.zeros(time_steps)
    disturbances = np.zeros(time_steps)
    estimated_disturbances = np.zeros(time_steps)
    tracking_errors = np.zeros(time_steps)
    pid_outputs = np.zeros(time_steps)

    states[0] = x

    # 训练数据缓冲区
    X_train = np.zeros((0, 4))  # 输入: [速度, 加速度, 控制输入, 时间]
    y_train = np.zeros((0, 1))  # 输出: 实际扰动

    # 性能指标
    rmse = []
    mae = []
    disturbance_est_error = []

    # 运行仿真
    start_time = time.time()
    for t in range(time_steps):
        current_time = t * dt

        # 当前扰动
        current_disturbance = disturbance[t]
        disturbances[t] = current_disturbance

        # 计算PID控制输入
        u_pid = pid.update(speed_ref[t], x[1], dt)
        pid_outputs[t] = u_pid

        # 使用神经网络估计扰动
        if t > 0:
            input_data = np.array([[x[1], x[2], controls[t - 1], current_time]])
            estimated_disturbance = disturbance_estimator.predict(input_data, verbose=0)[0, 0]
            estimated_disturbances[t] = estimated_disturbance

            # 补偿扰动
            u = u_pid - estimated_disturbance
        else:
            u = u_pid  # 第一个时间步没有估计值

        controls[t] = u

        # 系统状态更新
        x = system_dynamics(x, u, current_disturbance, current_time)
        states[t + 1] = x

        # 跟踪误差
        tracking_errors[t] = speed_ref[t] - x[1]

        # 计算性能指标
        if t > 0:
            rmse.append(np.sqrt(np.mean(tracking_errors[:t] ** 2)))
            mae.append(np.mean(np.abs(tracking_errors[:t])))
            disturbance_est_error.append(np.abs(current_disturbance - estimated_disturbance))

        # 收集训练数据
        if t > 0:
            X_train = np.vstack((X_train, [x[1], x[2], controls[t - 1], current_time]))
            y_train = np.vstack((y_train, current_disturbance))

            # 定期训练神经网络 (使用早停和学习率调度)
            if t % update_freq == 0 and len(X_train) >= batch_size:
                indices = np.random.choice(len(X_train), min(batch_size, len(X_train)), replace=False)

                # 设置学习率调度
                callbacks = [LearningRateScheduler(lr_scheduler)]

                # 训练模型
                disturbance_estimator.fit(
                    X_train[indices], y_train[indices],
                    epochs=epochs, batch_size=min(batch_size, len(X_train)),
                    callbacks=callbacks, verbose=0
                )

        # 打印进度
        if t % 1000 == 0:
            elapsed = time.time() - start_time
            progress = t / time_steps * 100
            eta = elapsed * (time_steps - t) / max(1, t)
            print(f"完成 {progress:.1f}%, 用时: {elapsed:.1f}s, ETA: {eta:.1f}s")

    # 计算最终性能指标
    final_rmse = np.sqrt(np.mean(tracking_errors ** 2))
    final_mae = np.mean(np.abs(tracking_errors))
    final_disturbance_error = np.mean(np.abs(disturbances - estimated_disturbances))

    print("\n性能指标:")
    print(f"RMSE: {final_rmse:.4f} m/s")
    print(f"MAE: {final_mae:.4f} m/s")
    print(f"扰动估计误差: {final_disturbance_error:.4f} N")

    return states, controls, speed_ref, disturbances, estimated_disturbances, tracking_errors, pid_outputs, rmse, mae, disturbance_est_error


# 绘制增强结果
def plot_results(states, controls, speed_ref, disturbances, estimated_disturbances, tracking_errors, pid_outputs, rmse,
                 mae, disturbance_est_error):
    time = np.linspace(0, sim_time, time_steps + 1)
    time_short = np.linspace(0, sim_time, time_steps)

    plt.figure(figsize=(18, 15))

    # 1. 速度跟踪
    plt.subplot(5, 2, 1)
    plt.plot(time_short, speed_ref, 'r--', label='参考速度')
    plt.plot(time, states[:, 1], 'b-', label='实际速度')
    plt.ylabel('速度 (m/s)')
    plt.legend()
    plt.grid(True)
    plt.title('速度跟踪')

    # 2. 跟踪误差
    plt.subplot(5, 2, 2)
    plt.plot(time_short, tracking_errors, 'm-')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('跟踪误差 (m/s)')
    plt.grid(True)
    plt.title('速度跟踪误差')

    # 3. 控制输入
    plt.subplot(5, 2, 3)
    plt.plot(time_short, controls, 'g-', label='补偿后')
    plt.plot(time_short, pid_outputs, 'r--', label='PID原始输出')
    plt.ylabel('控制输入 (N)')
    plt.legend()
    plt.grid(True)
    plt.title('控制输入')

    # 4. 扰动与估计
    plt.subplot(5, 2, 4)
    plt.plot(time_short, disturbances, 'r-', label='实际扰动')
    plt.plot(time_short, estimated_disturbances, 'b--', label='估计扰动')
    plt.ylabel('扰动 (N)')
    plt.legend()
    plt.grid(True)
    plt.title('扰动与估计')

    # 5. 扰动估计误差
    plt.subplot(5, 2, 5)
    plt.plot(time_short[1:], disturbance_est_error, 'c-')
    plt.ylabel('估计误差 (N)')
    plt.grid(True)
    plt.title('扰动估计误差')

    # 6. 位置变化
    plt.subplot(5, 2, 6)
    plt.plot(time, states[:, 0], 'm-')
    plt.ylabel('位置 (m)')
    plt.xlabel('时间 (s)')
    plt.grid(True)
    plt.title('位置变化')

    # 7. 加速度
    plt.subplot(5, 2, 7)
    plt.plot(time, states[:, 2], 'c-')
    plt.ylabel('加速度 (m/s²)')
    plt.xlabel('时间 (s)')
    plt.grid(True)
    plt.title('加速度')

    # 8. 性能指标随时间变化
    plt.subplot(5, 2, 8)
    plt.plot(time_short[1:], rmse, 'b-', label='RMSE')
    plt.plot(time_short[1:], mae, 'r-', label='MAE')
    plt.ylabel('误差')
    plt.xlabel('时间 (s)')
    plt.legend()
    plt.grid(True)
    plt.title('性能指标')

    # 9. 系统参数变化
    plt.subplot(5, 2, 9)
    t = np.arange(time_steps) * dt
    mass = 10.0 + 2.0 * np.sin(t / 5)
    friction = 0.5 + 0.1 * np.sin(t / 10)

    plt.plot(t, mass, 'b-', label='质量')
    plt.ylabel('质量 (kg)')
    plt.grid(True)

    ax2 = plt.twinx()
    ax2.plot(t, friction, 'r-', label='摩擦系数')
    ax2.set_ylabel('摩擦系数')

    lines, labels = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    plt.legend(lines + lines2, labels + labels2)
    plt.xlabel('时间 (s)')
    plt.title('时变系统参数')

    # 10. 局部放大图 (15-20秒)
    plt.subplot(5, 2, 10)
    start_idx = int(15 / dt)
    end_idx = int(20 / dt)

    plt.plot(t[start_idx:end_idx], speed_ref[start_idx:end_idx], 'r--', label='参考速度')
    plt.plot(t[start_idx:end_idx], states[start_idx:end_idx, 1], 'b-', label='实际速度')
    plt.ylabel('速度 (m/s)')
    plt.grid(True)
    plt.title('15-20秒速度跟踪细节')
    plt.legend()

    plt.tight_layout()
    plt.savefig('nn_disturbance_compensation_results.png', dpi=300)
    plt.show()


# 执行仿真
states, controls, speed_ref, disturbances, estimated_disturbances, tracking_errors, pid_outputs, rmse, mae, disturbance_est_error = run_simulation()

# 绘制结果
plot_results(states, controls, speed_ref, disturbances, estimated_disturbances, tracking_errors, pid_outputs, rmse, mae,
             disturbance_est_error)
