import numpy as np
import matplotlib.pyplot as plt

def road_figure(road_width: float, road_length: float, padding: float = 0):
    road_background = np.array([
        [-padding, -road_width - 0.5], [-padding, road_width + 0.5],
        [road_length + padding, road_width + 0.5], [road_length + padding, -road_width - 0.5]
    ])

    fig = plt.figure(1)
    plt.fill(road_background[:, 0], road_background[:, 1], 'lightgray')
    plt.plot(np.array([-padding, road_length + padding]), np.array([0, 0]), 'w--', dashes=(6, 9))
    plt.plot(np.array([-padding, road_length + padding]), np.array([road_width, road_width]), 'w')
    plt.plot(np.array([-padding, road_length + padding]), np.array([-road_width, -road_width]), 'w')
    plt.gca().set_aspect('equal')
    return fig

def bezier_path(control_points: np.ndarray, dt: float = 0.1) -> np.ndarray:
    order = len(control_points) - 1
    index = np.arange(1, order + 1)
    combine = np.concat([[1], np.cumprod((order - index + 1) / index)])
    k = np.arange(order + 1)
    return np.array([
        (combine * (t ** k) * ((1 - t) ** (order - k))) @ control_points
        for t in np.linspace(0, 1, int(1 / dt) + 1)
    ])

def ploy_path(init_state: np.ndarray, final_state: np.ndarray, dt: float = 0.1) -> np.ndarray:
    t0 = 0
    t1 = 1
    coeff_mat = np.array([
        [t0 ** 5,       t0 ** 4,        t0 ** 3,        t0 ** 2,    t0,     1],
        [5 * t0 ** 4,   4 * t0 ** 3,    3 * t0 ** 2,    2 * t0,     1,      0],
        [20 * t0 ** 3,  12 * t0 ** 2,   6 * t0,         2,          0,      0],
        [t1 ** 5,       t1 ** 4,        t1 ** 3,        t1 ** 2,    t1,     1],
        [5 * t1 ** 4,   4 * t1 ** 3,    3 * t1 ** 2,    2 * t1,     1,      0],
        [20 * t1 ** 3,  12 * t1 ** 2,   6 * t1,         2,          0,      0]
    ])
    x_state = np.concat([init_state[:, 0], final_state[:, 0]])
    y_state = np.concat([init_state[:, 1], final_state[:, 1]])
    a = np.linalg.solve(coeff_mat, x_state)
    b = np.linalg.solve(coeff_mat, y_state)
    return np.array([
        np.array([
            a[5] + a[4] * t + a[3] * (t ** 2) + a[2] * (t ** 3) + a[1] * (t ** 4) + a[0] * (t ** 5),
            b[5] + b[4] * t + b[3] * (t ** 2) + b[2] * (t ** 3) + b[1] * (t ** 4) + b[0] * (t ** 5)
        ])
        for t in np.linspace(0, 1, int(1 / dt) + 1)
    ])

ROAD_WIDTH = 3.5
ROAD_LENGTH = 50
DT = 0.01

def main_poly():
    fig = road_figure(ROAD_WIDTH, ROAD_LENGTH, padding=5)

    velocity = 25
    accelerate = 0
    init_state = np.array([
        [0, -ROAD_WIDTH / 2],
        [velocity, 0],
        [accelerate, 0]
    ])
    final_state = np.array([
        [ROAD_LENGTH, ROAD_WIDTH / 2],
        [velocity, 0],
        [accelerate, 0]
    ])
    path = ploy_path(init_state, final_state, dt=DT)

    axes = fig.gca()
    axes.plot(path[:, 0], path[:, 1], 'g')

    plt.show()

def main_bezier():
    fig = road_figure(ROAD_WIDTH, ROAD_LENGTH, padding=5)

    control_points = np.array([
        [0, -ROAD_WIDTH / 2],
        [ROAD_LENGTH / 2, -ROAD_WIDTH / 2],
        [ROAD_LENGTH / 2, ROAD_WIDTH / 2],
        [ROAD_LENGTH, ROAD_WIDTH / 2]
    ])
    path = bezier_path(control_points, dt=DT)

    axes = fig.gca()
    axes.plot(control_points[:, 0], control_points[:, 1], 'rx')
    plt.plot(control_points[:, 0], control_points[:, 1], 'r')
    axes.plot(path[:, 0], path[:, 1], 'g')

    plt.show()

if __name__=='__main__':
    main_poly()
