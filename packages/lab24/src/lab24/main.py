import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from matplotlib.patches import Circle
import matplotlib.animation as animation
import os


class Robot:
    """机器人运动模型"""

    def __init__(self, x0, y0, vx0=0, vy0=0):
        # 状态: [x, y, vx, vy]
        self.state = np.array([x0, y0, vx0, vy0])

    def update(self, u, dt):
        """根据控制输入更新机器人状态"""
        x, y, vx, vy = self.state
        ax, ay = u

        # 欧拉积分更新状态
        x_new = x + vx * dt
        y_new = y + vy * dt
        vx_new = vx + ax * dt
        vy_new = vy + ay * dt

        self.state = np.array([x_new, y_new, vx_new, vy_new])
        return self.state


class Obstacle:
    """障碍物类"""

    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius


def compute_safety_barrier(robot_state, obstacles: list[Obstacle], r_safe=0.5):
    """计算安全屏障函数值h(x)和其导数dh/dt"""
    x, y, vx, vy = robot_state

    # 计算到最近障碍物的距离
    min_distance = float('inf')
    closest_obs: Obstacle
    for obs in obstacles:
        dx = x - obs.x
        dy = y - obs.y
        distance = np.sqrt(dx ** 2 + dy ** 2)
        if distance < min_distance:
            min_distance = distance
            closest_obs = obs

    # 安全屏障函数值
    h = min_distance - closest_obs.radius - r_safe

    # 计算h的时间导数
    if min_distance > 0:  # 避免除以零
        dh_dt = (dx * vx + dy * vy) / min_distance
    else:
        dh_dt = 0

    return h ** 3, 3 * h ** 2 * dh_dt, closest_obs
    # return h, dh_dt, closest_obs


def cbf_qp_controller(robot_state, obstacles, target, dt, r_safe=0.5, alpha=2.0, u_max=1.0):
    """基于安全屏障函数的QP控制器"""
    x, y, vx, vy = robot_state

    # 基本跟踪控制律
    kp = 0.5  # 位置比例增益
    kd = 0.3  # 速度比例增益
    ux_des = kp * (target[0] - x) - kd * vx
    uy_des = kp * (target[1] - y) - kd * vy

    # 计算安全屏障函数
    h, dh_dt, closest_obs = compute_safety_barrier(robot_state, obstacles, r_safe)

    # 如果系统安全，直接使用期望控制
    if h > 0 and dh_dt > -alpha * h:
        return np.array([ux_des, uy_des])

    # 否则，求解QP优化问题，在满足CBF约束的前提下接近期望控制
    def objective(u):
        """目标函数: 最小化与期望控制的偏差"""
        return (u[0] - ux_des) ** 2 + (u[1] - uy_des) ** 2

    def constraint(u):
        """安全屏障约束: dh/dt >= -alpha * h"""
        # 计算dh/dt关于控制输入的雅可比矩阵
        x, y, vx, vy = robot_state
        dx = x - closest_obs.x
        dy = y - closest_obs.y
        distance = np.sqrt(dx ** 2 + dy ** 2)

        if distance > 0:
            d_dh_dt_du = np.array([dx / distance, dy / distance]) * dt
        else:
            d_dh_dt_du = np.array([0, 0])

        # 约束: dh/dt + d_dh_dt_du * u >= -alpha * h
        return dh_dt + np.dot(d_dh_dt_du, u) + alpha * h

    # 控制约束
    bounds = [(-u_max, u_max), (-u_max, u_max)]
    cons = {'type': 'ineq', 'fun': constraint}

    # 求解优化问题
    result = minimize(objective, [ux_des, uy_des], method='SLSQP', bounds=bounds, constraints=cons)

    return result.x


def simulate(save_animation=False, animation_path='cbf_obstacle_avoidance.gif'):
    """运行仿真并可视化结果"""
    # 创建保存目录（如果不存在）
    if save_animation:
        dir_path = os.path.dirname(animation_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)

    # 初始化机器人和障碍物
    robot = Robot(x0=0, y0=0)
    obstacles = [
        Obstacle(2, 2, 0.5),
        Obstacle(3, 1, 0.3),
        Obstacle(4, 3, 0.4)
    ]

    # 目标位置
    target = np.array([3, 3])

    # 仿真参数
    dt = 0.1
    total_time = 60
    steps = int(total_time / dt)

    # 存储轨迹和状态
    trajectory = np.zeros((steps + 1, 4))
    trajectory[0] = robot.state
    controls = np.zeros((steps, 2))
    h_values = np.zeros(steps + 1)

    # 运行仿真
    for i in range(steps):
        u = cbf_qp_controller(robot.state, obstacles, target, dt)
        state = robot.update(u, dt)
        trajectory[i + 1] = state
        controls[i] = u
        h_values[i + 1], _, _ = compute_safety_barrier(state, obstacles)

    # 可视化结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 绘制轨迹和障碍物
    ax1 = axes[0, 0]
    for obs in obstacles:
        # 绘制障碍物
        circle = Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.7)
        ax1.add_patch(circle)
        # 绘制安全区域
        safe_circle = Circle((obs.x, obs.y), obs.radius + 0.5, color='yellow', alpha=0.2)
        ax1.add_patch(safe_circle)

    # 绘制目标和轨迹
    ax1.plot(target[0], target[1], 'go', markersize=10, label='Target')
    ax1.plot(trajectory[:, 0], trajectory[:, 1], 'b-', label='Robot Trajectory')

    # 设置坐标轴
    ax1.set_xlim(-1, 6)
    ax1.set_ylim(-1, 6)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_title('CBF-Based Obstacle Avoidance')
    ax1.legend()
    ax1.grid(True)

    # 绘制速度曲线
    ax2 = axes[0, 1]
    time = np.arange(steps + 1) * dt
    ax2.plot(time, trajectory[:, 2], 'r-', label='vx')
    ax2.plot(time, trajectory[:, 3], 'g-', label='vy')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity')
    ax2.set_title('Robot Velocity')
    ax2.legend()
    ax2.grid(True)

    # 绘制控制输入曲线
    ax3 = axes[1, 0]
    time_ctrl = np.arange(steps) * dt
    ax3.plot(time_ctrl, controls[:, 0], 'r-', label='ux')
    ax3.plot(time_ctrl, controls[:, 1], 'g-', label='uy')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Control Input')
    ax3.set_title('Control Inputs')
    ax3.legend()
    ax3.grid(True)

    # 绘制安全屏障函数值
    ax4 = axes[1, 1]
    ax4.plot(time, h_values, 'b-')
    ax4.axhline(y=0, color='r', linestyle='--', label='Safety Threshold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('CBF Value (h(x))')
    ax4.set_title('Safety Barrier Function Value')
    ax4.legend()
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('cbf_simulation_results.png')
    plt.show()

    # 动画可视化
    fig_ani, ax_ani = plt.subplots(figsize=(10, 8))
    ax_ani.set_xlim(-1, 6)
    ax_ani.set_ylim(-1, 6)
    ax_ani.set_xlabel('X')
    ax_ani.set_ylabel('Y')
    ax_ani.set_title('CBF-Based Obstacle Avoidance (Animation)')

    # 绘制障碍物和安全区域（静态）
    for obs in obstacles:
        circle = Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.7)
        ax_ani.add_patch(circle)
        safe_circle = Circle((obs.x, obs.y), obs.radius + 0.5, color='yellow', alpha=0.2)
        ax_ani.add_patch(safe_circle)

    # 绘制目标（静态）
    ax_ani.plot(target[0], target[1], 'go', markersize=10)

    # 初始化机器人位置和轨迹（动态）
    robot_circle = Circle((trajectory[0, 0], trajectory[0, 1]), 0.1, color='blue')
    ax_ani.add_patch(robot_circle)
    line, = ax_ani.plot([], [], 'b-', lw=2)

    # 帧计数器和文本显示
    frame_text = ax_ani.text(0.02, 0.95, '', transform=ax_ani.transAxes)
    time_text = ax_ani.text(0.02, 0.90, '', transform=ax_ani.transAxes)
    h_text = ax_ani.text(0.02, 0.85, '', transform=ax_ani.transAxes)

    def init():
        line.set_data([], [])
        robot_circle.center = (trajectory[0, 0], trajectory[0, 1])
        frame_text.set_text('')
        time_text.set_text('')
        h_text.set_text('')
        return line, robot_circle, frame_text, time_text, h_text

    def animate(i):
        line.set_data(trajectory[:i + 1, 0], trajectory[:i + 1, 1])
        robot_circle.center = (trajectory[i, 0], trajectory[i, 1])
        frame_text.set_text(f'Frame: {i}/{steps}')
        time_text.set_text(f'Time: {i * dt:.1f}s')
        h_text.set_text(f'CBF Value: {h_values[i]:.3f}')
        return line, robot_circle, frame_text, time_text, h_text

    # 创建动画
    ani = animation.FuncAnimation(fig_ani, animate, frames=steps,
                                  init_func=init, blit=True, interval=50)

    plt.tight_layout()
    plt.show()

    # 保存动画
    if save_animation:
        print(f"Saving animation to {animation_path}...")
        try:
            # 尝试使用不同的writer，优先使用ffmpeg
            try:
                ani.save(animation_path, writer='ffmpeg', fps=20)
            except:
                ani.save(animation_path, writer='pillow', fps=20)
            print(f"Animation saved successfully to {animation_path}")
        except Exception as e:
            print(f"Error saving animation: {e}")
            print("Animation saving requires either ffmpeg or pillow installed.")


def main():
    # 设置为True以保存动画
    simulate(save_animation=False, animation_path='results/cbf_obstacle_avoidance.gif')


if __name__ == "__main__":
    main()
