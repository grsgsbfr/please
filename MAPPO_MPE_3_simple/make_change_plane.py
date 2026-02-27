import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D, art3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Polygon


def change_plane(coords, pos_x, pos_y, pos_z, yaw, phi, scale):
    # 创建平移矩阵
    translate_matrix = np.array([[1, 0, 0, pos_x],
                                 [0, 1, 0, pos_y],
                                 [0, 0, 1, pos_z],
                                 [0, 0, 0, 1]])

    # 创建缩放矩阵
    scale_matrix = np.diag([scale, scale, scale, 1])

    # 绕z轴旋转的旋转矩阵（偏航角）
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    yaw_matrix = np.array([[c, -s, 0, 0],
                           [s, c, 0, 0],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])

    # 绕y轴旋转的旋转矩阵（俯仰角）
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    pitch_matrix = np.array([[c, 0, s, 0],
                             [0, 1, 0, 0],
                             [-s, 0, c, 0],
                             [0, 0, 0, 1]])
    '''# 绕x轴旋转的旋转矩阵（俯仰角）
    c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    pitch_matrix = np.array([[1, 0, 0, 0],
                            [0, c, -s, 0],
                            [0, s, c, 0],
                            [0, 0, 0, 1]])'''
    # 组合变换
    transform = translate_matrix @ scale_matrix @ yaw_matrix @ pitch_matrix

    # 应用变换
    coords_homogeneous = np.hstack([coords, np.ones((coords.shape[0], 1))])
    transformed_coords = coords_homogeneous @ transform.T
    return transformed_coords[:, :3]


def make_change_plane(ax, color, pos_x, pos_y, pos_z, yaw, phi, scale):
    # 不透明度定义
    alpha = 0.35
    # 机身：一个长方体
    fuselage = np.array([
        [-2.5, -0.25, -0.25], [-2.5, 0.25, -0.25], [2.5, 0.25, -0.25], [2.5, -0.25, -0.25],  # 底部四个点
        [-2.5, -0.25, 0.25], [-2.5, 0.25, 0.25], [2.2, 0.25, 0.25], [2.2, -0.25, 0.25]  # 顶部四个点
    ])
    fuselage = change_plane(fuselage, pos_x, pos_y, pos_z, yaw, phi, scale)
    # 主翼：简单的扁平长方体
    '''main_wing = np.array([
        [-0.75, -4, -0.05], [-0.75, 4, -0.05], [0.75, 4, -0.05], [0.75, -4, -0.05], # 底部四个点
        [-0.75, -4, 0.05], [-0.75, 4, 0.05], [0.75, 4, 0.05], [0.75, -4, 0.05] # 顶部四个点
    ])'''
    main_wing1 = np.array([
        [-0.75, 0, -0.05], [-0.75, 3, -0.05], [0.3, 3, -0.05], [0.75, 0, -0.05],  # 底部四个点
        [-0.75, 0, 0.05], [-0.75, 3, 0.05], [0.3, 3, 0.05], [0.75, 0, 0.05]  # 顶部四个点
    ])
    main_wing2 = np.array([
        [-0.75, -3, -0.05], [-0.75, 0, -0.05], [0.75, 0, -0.05], [0.3, -3, -0.05],  # 底部四个点
        [-0.75, -3, 0.05], [-0.75, 0, 0.05], [0.75, 0, 0.05], [0.3, -3, 0.05]  # 顶部四个点
    ])
    main_wing1 = change_plane(main_wing1, pos_x, pos_y, pos_z, yaw, phi, scale)
    main_wing2 = change_plane(main_wing2, pos_x, pos_y, pos_z, yaw, phi, scale)
    # 尾翼：简单的扁平长方体
    tail_wing1 = np.array([
        [-2.5, 0, 0.1], [-2.5, 1, 0.1], [-2, 1, 0.1], [-1.5, 0, 0.1],  # 底部四个点
        [-2.5, 0, 0.25], [-2.5, 1, 0.25], [-2, 1, 0.25], [-1.5, 0, 0.25]  # 顶部四个点
    ])
    tail_wing2 = np.array([
        [-2.5, -1, 0.1], [-2.5, 0, 0.1], [-1.5, 0, 0.1], [-2, -1, 0.1],  # 底部四个点
        [-2.5, -1, 0.25], [-2.5, 0, 0.25], [-1.5, 0, 0.25], [-2, -1, 0.25]  # 顶部四个点
    ])
    tail_wing1 = change_plane(tail_wing1, pos_x, pos_y, pos_z, yaw, phi, scale)
    tail_wing2 = change_plane(tail_wing2, pos_x, pos_y, pos_z, yaw, phi, scale)
    # 垂直翼：竖直梯形
    turn_wing = np.array([
        [-2.5, -0.01, 0.25], [-2.5, 0.01, 0.25], [-1.5, 0.01, 0.25], [-1.5, -0.01, 0.25],  # 底部四个点
        [-2.5, -0.01, 1], [-2.5, 0.01, 1], [-2, 0.01, 1], [-2, -0.01, 1]  # 顶部四个点
    ])
    turn_wing = change_plane(turn_wing, pos_x, pos_y, pos_z, yaw, phi, scale)
    # 绘制机身
    faces_fuselage = [[fuselage[j] for j in [0, 1, 5, 4]],
                      [fuselage[j] for j in [2, 3, 7, 6]],
                      [fuselage[j] for j in [0, 3, 7, 4]],
                      [fuselage[j] for j in [1, 2, 6, 5]],
                      [fuselage[j] for j in [4, 5, 6, 7]],
                      [fuselage[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_fuselage, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))

    # 绘制主翼
    faces_main_wing1 = [[main_wing1[j] for j in [0, 1, 5, 4]],
                        [main_wing1[j] for j in [2, 3, 7, 6]],
                        [main_wing1[j] for j in [0, 3, 7, 4]],
                        [main_wing1[j] for j in [1, 2, 6, 5]],
                        [main_wing1[j] for j in [4, 5, 6, 7]],
                        [main_wing1[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_main_wing1, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))
    faces_main_wing2 = [[main_wing2[j] for j in [0, 1, 5, 4]],
                        [main_wing2[j] for j in [2, 3, 7, 6]],
                        [main_wing2[j] for j in [0, 3, 7, 4]],
                        [main_wing2[j] for j in [1, 2, 6, 5]],
                        [main_wing2[j] for j in [4, 5, 6, 7]],
                        [main_wing2[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_main_wing2, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))

    # 绘制尾翼
    faces_tail_wing1 = [[tail_wing1[j] for j in [0, 1, 5, 4]],
                        [tail_wing1[j] for j in [2, 3, 7, 6]],
                        [tail_wing1[j] for j in [0, 3, 7, 4]],
                        [tail_wing1[j] for j in [1, 2, 6, 5]],
                        [tail_wing1[j] for j in [4, 5, 6, 7]],
                        [tail_wing1[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_tail_wing1, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))
    faces_tail_wing2 = [[tail_wing2[j] for j in [0, 1, 5, 4]],
                        [tail_wing2[j] for j in [2, 3, 7, 6]],
                        [tail_wing2[j] for j in [0, 3, 7, 4]],
                        [tail_wing2[j] for j in [1, 2, 6, 5]],
                        [tail_wing2[j] for j in [4, 5, 6, 7]],
                        [tail_wing2[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_tail_wing2, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))

    # 绘制垂直翼
    faces_turn_wing = [[turn_wing[j] for j in [0, 1, 5, 4]],
                       [turn_wing[j] for j in [2, 3, 7, 6]],
                       [turn_wing[j] for j in [0, 3, 7, 4]],
                       [turn_wing[j] for j in [1, 2, 6, 5]],
                       [turn_wing[j] for j in [4, 5, 6, 7]],
                       [turn_wing[j] for j in [0, 1, 2, 3]]]
    ax.add_collection3d(
        Poly3DCollection(faces_turn_wing, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha))


if __name__ == '__main__':
    # 创建图和3D坐标轴
    fig = plt.figure()

    ax = fig.add_subplot(111, projection='3d')
    # 设置坐标轴的显示范围
    ax.set_xlim([-5, 5])
    ax.set_ylim([-5, 5])
    ax.set_zlim([-5, 5])

    # 设置坐标轴标签
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')


    pos_x, pos_y, pos_z, yaw, phi, scale=0,0,0,0,0,1
    color='r'
    # 绘制无人机
    make_change_plane(ax,color,pos_x, pos_y, pos_z, yaw, phi, scale)


    # 显示图形
    plt.show()