import heapq
import math
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

plt.rcParams['font.family'] = 'Microsoft YaHei'# 或其他支持特殊字符的字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.g = float('inf')
        self.h = 0
        self.f = float('inf')
        self.parent = None
        self.cost = 1  # 移动成本

    def __lt__(self, other):
        return self.f < other.f


class Grid:
    def __init__(self, width, height, obstacles=None):
        self.width = width
        self.height = height
        self.obstacles = obstacles if obstacles else set()
        self.nodes = [[Node(x, y) for y in range(height)] for x in range(width)]

    def is_valid(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and (x, y) not in self.obstacles

    def get_neighbors(self, node):
        neighbors = []
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]

        for dx, dy in directions:
            x, y = node.x + dx, node.y + dy
            if self.is_valid(x, y):
                neighbor = self.nodes[x][y]
                # 对角线移动成本更高
                # cost = 1.4 if dx != 0 and dy != 0 else 1
                cost = 2 if dx != 0 and dy != 0 else 1
                neighbors.append((neighbor, cost))
        return neighbors

    def heuristic(self, node, goal):
        # 欧几里得距离
        # return math.sqrt((node.x - goal.x) ** 2 + (node.y - goal.y) ** 2)
        # 曼哈顿距离
        return abs(node.x - goal.x) + abs(node.y - goal.y)


class PathPlanner:
    def __init__(self, grid):
        self.grid = grid

    def dijkstra(self, start, goal, speed_factor=1.0):
        """Dijkstra算法实现"""
        start_node = self.grid.nodes[start[0]][start[1]]
        goal_node = self.grid.nodes[goal[0]][goal[1]]

        open_set = []
        heapq.heappush(open_set, (0, start_node))
        start_node.g = 0

        visited = set()
        path = []
        steps = []

        while open_set:
            current_cost, current_node = heapq.heappop(open_set)

            if current_node == goal_node:
                # 构建路径
                while current_node:
                    path.append((current_node.x, current_node.y))
                    current_node = current_node.parent
                path.reverse()
                steps.append((visited.copy(), path.copy()))
                return path, steps

            visited.add((current_node.x, current_node.y))
            steps.append((visited.copy(), path.copy()))

            # 速度控制
            time.sleep(0.1 / speed_factor)

            for neighbor, cost in self.grid.get_neighbors(current_node):
                if (neighbor.x, neighbor.y) in visited:
                    continue

                tentative_g = current_node.g + cost

                if tentative_g < neighbor.g:
                    neighbor.parent = current_node
                    neighbor.g = tentative_g
                    heapq.heappush(open_set, (neighbor.g, neighbor))

        return [], steps

    def a_star(self, start, goal, speed_factor=1.0):
        """A*算法实现"""
        start_node = self.grid.nodes[start[0]][start[1]]
        goal_node = self.grid.nodes[goal[0]][goal[1]]

        open_set = []
        heapq.heappush(open_set, (0, start_node))
        start_node.g = 0
        start_node.h = self.grid.heuristic(start_node, goal_node)
        start_node.f = start_node.g + start_node.h

        visited = set()
        path = []
        steps = []

        while open_set:
            _, current_node = heapq.heappop(open_set)

            if current_node == goal_node:
                # 构建路径
                while current_node:
                    path.append((current_node.x, current_node.y))
                    current_node = current_node.parent
                path.reverse()
                steps.append((visited.copy(), path.copy()))
                return path, steps

            visited.add((current_node.x, current_node.y))
            steps.append((visited.copy(), path.copy()))

            # 速度控制
            time.sleep(0.1 / speed_factor)

            for neighbor, cost in self.grid.get_neighbors(current_node):
                if (neighbor.x, neighbor.y) in visited:
                    continue

                tentative_g = current_node.g + cost

                if tentative_g < neighbor.g:
                    neighbor.parent = current_node
                    neighbor.g = tentative_g
                    neighbor.h = self.grid.heuristic(neighbor, goal_node)
                    neighbor.f = neighbor.g + neighbor.h
                    heapq.heappush(open_set, (neighbor.f, neighbor))

        return [], steps

    def bellman_ford(self, start, goal, speed_factor=1.0):
        """Bellman-Ford算法实现"""
        start_node = self.grid.nodes[start[0]][start[1]]
        goal_node = self.grid.nodes[goal[0]][goal[1]]

        # 初始化所有节点的g值
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                node = self.grid.nodes[x][y]
                node.g = float('inf')
                node.parent = None

        start_node.g = 0

        visited = set()
        path = []
        steps = []

        # 松弛操作
        for _ in range(self.grid.width * self.grid.height - 1):
            relaxed = False
            for x in range(self.grid.width):
                for y in range(self.grid.height):
                    current_node = self.grid.nodes[x][y]
                    if current_node.g == float('inf'):
                        continue

                    for neighbor, cost in self.grid.get_neighbors(current_node):
                        if current_node.g + cost < neighbor.g:
                            neighbor.g = current_node.g + cost
                            neighbor.parent = current_node
                            relaxed = True
                            visited.add((neighbor.x, neighbor.y))
                            steps.append((visited.copy(), path.copy()))
                            # 速度控制
                            time.sleep(0.1 / speed_factor)

            if not relaxed:
                break

        # 检查负权环
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                current_node = self.grid.nodes[x][y]
                if current_node.g == float('inf'):
                    continue

                for neighbor, cost in self.grid.get_neighbors(current_node):
                    if current_node.g + cost < neighbor.g:
                        print("图中存在负权环")
                        return [], steps

        # 构建路径
        if goal_node.parent is not None:
            current_node = goal_node
            while current_node:
                path.append((current_node.x, current_node.y))
                current_node = current_node.parent
            path.reverse()
            steps.append((visited.copy(), path.copy()))

        return path, steps

    def d_star(self, start, goal, obstacles, speed_factor=1.0):
        """D*算法实现 - 修复版本"""
        grid = Grid(20, 20, obstacles)
        start_node = grid.nodes[start[0]][start[1]]
        goal_node = grid.nodes[goal[0]][goal[1]]

        # 初始化所有节点
        for x in range(grid.width):
            for y in range(grid.height):
                node = grid.nodes[x][y]
                node.g = float('inf')  # 实际代价
                node.rhs = float('inf')  # 预期代价
                node.parent = None  # 用于路径回溯

        # 目标节点的预期代价为0
        goal_node.rhs = 0
        goal_node.key = (grid.heuristic(goal_node, start_node), 0)

        open_list = [(goal_node.key, goal_node)]
        visited = set()
        path = []
        steps = []

        def calculate_key(node):
            """计算节点的优先级键值"""
            return (min(node.g, node.rhs) + grid.heuristic(node, start_node),
                    min(node.g, node.rhs))

        def update_vertex(u):
            """更新节点状态并调整开放列表"""
            if u != goal_node:  # 目标节点的rhs固定为0
                # 计算u的最小rhs值和最佳父节点
                min_rhs = float('inf')
                best_parent = None
                for neighbor, cost in grid.get_neighbors(u):
                    if neighbor.g + cost < min_rhs:
                        min_rhs = neighbor.g + cost
                        best_parent = neighbor
                u.rhs = min_rhs
                u.parent = best_parent  # 记录路径父节点

            # 从开放列表中移除u
            open_list[:] = [(key, node) for key, node in open_list if node != u]

            # 如果g和rhs不相等，将u加入开放列表
            if u.g != u.rhs:
                u.key = calculate_key(u)
                heapq.heappush(open_list, (u.key, u))

        # 主循环：处理开放列表中的节点
        while open_list:
            _, u = heapq.heappop(open_list)
            visited.add((u.x, u.y))
            steps.append((visited.copy(), path.copy()))
            time.sleep(0.1 / speed_factor)  # 速度控制

            # 如果到达起点，退出循环
            if u == start_node:
                break

            # 处理节点状态
            if u.g > u.rhs:
                u.g = u.rhs
                # 更新所有邻居
                for neighbor, _ in grid.get_neighbors(u):
                    update_vertex(neighbor)
            else:
                u.g = float('inf')
                update_vertex(u)
                # 更新所有邻居
                for neighbor, _ in grid.get_neighbors(u):
                    update_vertex(neighbor)

        # 构建路径（从起点到终点）
        path = []
        if start_node.parent is not None:  # 确保起点有父节点
            current_node = start_node
            while current_node != goal_node:
                path.append((current_node.x, current_node.y))
                if current_node.parent is None:
                    print("警告：路径不完整，可能存在循环")
                    break
                current_node = current_node.parent
            path.append((goal_node.x, goal_node.y))

        steps.append((visited.copy(), path.copy()))
        return path, steps

    def d_star_lite(self, start, goal, obstacles, speed_factor=1.0):
        """D* Lite算法实现 - 修复版本"""
        grid = Grid(20, 20, obstacles)
        start_node = grid.nodes[start[0]][start[1]]
        goal_node = grid.nodes[goal[0]][goal[1]]

        # 初始化所有节点
        for x in range(grid.width):
            for y in range(grid.height):
                node = grid.nodes[x][y]
                node.g = float('inf')
                node.rhs = float('inf')
                node.key = (float('inf'), float('inf'))
                node.parent = None  # 添加父节点属性用于路径回溯

        start_node.rhs = 0
        start_node.key = (grid.heuristic(start_node, goal_node), 0)

        open_list = [(start_node.key, start_node)]
        closed_set = set()
        km = 0  # 动态权重，用于环境变化

        visited = set()
        path = []
        steps = []

        def calculate_key(node):
            return (min(node.g, node.rhs) + grid.heuristic(node, goal_node) + km,
                    min(node.g, node.rhs))

        def update_vertex(u):
            # 计算u的最小rhs值和最佳父节点
            if u != start_node:  # 起点的rhs固定为0
                min_rhs = float('inf')
                best_parent = None
                for neighbor, cost in grid.get_neighbors(u):
                    if neighbor.g + cost < min_rhs:
                        min_rhs = neighbor.g + cost
                        best_parent = neighbor
                u.rhs = min_rhs
                u.parent = best_parent  # 记录路径父节点

            # 从open_list中移除u
            open_list[:] = [(key, node) for key, node in open_list if node != u]

            # 如果g和rhs不相等，将u加入open_list
            if u.g != u.rhs:
                u.key = calculate_key(u)
                heapq.heappush(open_list, (u.key, u))

        # 主循环：计算最短路径
        def compute_shortest_path():
            while open_list and (open_list[0][0] < calculate_key(goal_node) or
                                 goal_node.rhs > goal_node.g):
                _, u = heapq.heappop(open_list)
                closed_set.add(u)

                visited.add((u.x, u.y))
                steps.append((visited.copy(), path.copy()))
                time.sleep(0.1 / speed_factor)

                if u.g > u.rhs:
                    u.g = u.rhs
                else:
                    u.g = float('inf')
                    update_vertex(u)

                # 更新所有邻居
                for neighbor, _ in grid.get_neighbors(u):
                    if neighbor not in closed_set:
                        update_vertex(neighbor)

        # 执行路径搜索
        compute_shortest_path()

        # 构建路径（从终点回溯到起点）
        path = []
        if goal_node.parent is not None:  # 确保终点有父节点
            current_node = goal_node
            while current_node != start_node:
                path.append((current_node.x, current_node.y))
                if current_node.parent is None:  # 防止循环
                    print("警告：路径不完整，可能存在循环")
                    break
                current_node = current_node.parent
            path.append((start_node.x, start_node.y))
            path.reverse()  # 反转路径，使其从起点到终点

        steps.append((visited.copy(), path.copy()))
        return path, steps




def visualize(grid, path, visited, title="Path Planning"):
    """可视化路径规划结果"""
    plt.figure(figsize=(6, 6))
    plt.title(title)

    # 绘制障碍物
    obstacle_x = [x for x, y in grid.obstacles]
    obstacle_y = [y for x, y in grid.obstacles]
    plt.scatter(obstacle_x, obstacle_y, c='black', s=100, marker='s')

    # 绘制访问过的节点
    visited_x = [x for x, y in visited]
    visited_y = [y for x, y in visited]
    plt.scatter(visited_x, visited_y, c='lightblue', s=50, alpha=0.5)

    # 绘制路径
    if path:
        path_x = [x for x, y in path]
        path_y = [y for x, y in path]
        plt.plot(path_x, path_y, 'r-', linewidth=2)

    # 设置坐标轴范围
    plt.xlim(-1, grid.width)
    plt.ylim(-1, grid.height)

    # 添加网格
    plt.grid(True)

    plt.show()


def animate_path(grid, steps, title="Path Planning Animation"):
    """动画展示路径规划过程"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title(title)

    # 绘制障碍物
    obstacle_x = [x for x, y in grid.obstacles]
    obstacle_y = [y for x, y in grid.obstacles]
    ax.scatter(obstacle_x, obstacle_y, c='black', s=100, marker='s')

    # 初始化访问点和路径
    visited_plot, = ax.plot([], [], 'bo', alpha=0.5)
    path_plot, = ax.plot([], [], 'r-', linewidth=2)

    # 设置坐标轴范围
    ax.set_xlim(-1, grid.width)
    ax.set_ylim(-1, grid.height)

    # 添加网格
    ax.grid(True)

    def update(frame):
        visited, path = steps[frame]

        # 更新访问点
        visited_x = [x for x, y in visited]
        visited_y = [y for x, y in visited]
        visited_plot.set_data(visited_x, visited_y)

        # 更新路径
        if path:
            path_x = [x for x, y in path]
            path_y = [y for x, y in path]
            path_plot.set_data(path_x, path_y)

        return visited_plot, path_plot

    ani = FuncAnimation(fig, update, frames=len(steps), interval=200, blit=True)
    plt.show()

    return ani


# 主函数
def main():
    # 创建网格和障碍物
    width, height = 20, 20
    obstacles = set([(5, y) for y in range(3, 18)] +
                    [(15, y) for y in range(2, 17)] +
                    [(x, 5) for x in range(7, 18)] +
                    [(x, 15) for x in range(3, 13)])

    grid = Grid(width, height, obstacles)
    planner = PathPlanner(grid)

    start = (2, 2)
    goal = (18, 18)

    # 选择算法
    algorithms = {
        "1": ("Dijkstra", lambda: planner.dijkstra(start, goal, speed_factor=2.0)),
        "2": ("A*", lambda: planner.a_star(start, goal, speed_factor=2.0)),
        "3": ("Bellman-Ford", lambda: planner.bellman_ford(start, goal, speed_factor=1.0)),
        "4": ("D*", lambda: planner.d_star(start, goal, obstacles, speed_factor=1.0)),
        "5": ("D* Lite", lambda: planner.d_star_lite(start, goal, obstacles, speed_factor=1.0))
    }

    print("选择要运行的算法:")
    for key, (name, _) in algorithms.items():
        print(f"{key}. {name}")

    choice = input("请输入数字 (1-5): ")

    if choice in algorithms:
        name, algorithm = algorithms[choice]
        print(f"运行 {name} 算法...")

        path, steps = algorithm()

        if path:
            print(f"找到路径! 路径长度: {len(path)}")
            # 可视化最终结果
            visualize(grid, path, set([(x, y) for x, y, *_ in steps[-1][0]]), f"{name} 路径规划结果")
            # 动画展示路径规划过程
            animate_path(grid, steps, f"{name} 路径规划过程")
        else:
            print("未找到路径!")
    else:
        print("无效选择")


if __name__ == "__main__":
    main()
