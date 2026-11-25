
import matplotlib.pyplot as plt
from .rrt import RRT
from .rrt_star import RRTStar

def main():
    # Method = RRT
    Method = lambda *args, **kwargs: RRTStar(*args, **kwargs, neighbour_radius=5.0)

    gx = 6.0
    gy = 10.0

    print("start " + __file__)
    fig = plt.figure(1)

    # camera = Camera(fig)  # 保存动图时使用
    camera = None  # 不保存动图时，camara为None
    show_animation = True
    # ====Search Path with RRT====
    obstacleList = [
        (5, 5, 1),
        # (3, 6, 2),
        (3, 8, 2),
        (3, 10, 2),
        (7, 5, 2),
        (9, 5, 2),
        (8, 10, 1),
        (6, 12, 1),
    ]  # [x,y,size(radius)]
    # Set Initial parameters
    rrt = Method(
        start=[0, 0],
        goal=[gx, gy],
        rand_area=[-2, 15],
        obstacle_list=obstacleList,
        play_area=[-2, 12, 0, 14],
        robot_radius=0.5,
        expand_dis=1,
        max_iter = 1000
    )
    path = rrt.planning(animation=show_animation, camera=camera)

    if path is None:
        print("Cannot find path")
    else:
        print("found path!!")

        # Draw final path
        if show_animation:
            rrt.draw_graph(camera=camera)
            plt.grid(True)
            plt.pause(0.01)
            plt.plot([x for (x, y) in path], [y for (x, y) in path], '-r')
            if camera != None:
                camera.snap()
                animation = camera.animate()
                animation.save('trajectory.gif')
            plt.figure(2)
            plt.axis("equal")
            plt.axis((-2, 15, -2, 15))
            plt.grid(True)
            plt.plot([x for (x, y) in path], [y for (x, y) in path], '-r')
            plt.show()

if __name__ == '__main__':
    main()
