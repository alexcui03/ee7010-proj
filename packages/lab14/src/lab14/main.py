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

def main():
    road_width = 3.5
    road_length = 50
    dt = 0.01
    fig = road_figure(road_width, road_length, padding=5)

    velocity = 25
    accelerate = 0
    init_state = np.array([
        [0, -road_width / 2],
        [velocity, 0],
        [accelerate, 0]
    ])
    final_state = np.array([
        [road_length, road_width / 2],
        [velocity, 0],
        [accelerate, 0]
    ])
    path = ploy_path(init_state, final_state, dt=dt)

    axes = fig.gca()
    axes.plot(path[:, 0], path[:, 1], 'g')

    plt.show()

if __name__=='__main__':
    main()
