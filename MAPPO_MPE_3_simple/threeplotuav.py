import math
from matplotlib.patches import Polygon
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from matplotlib.patches import Wedge
import matplotlib.animation as animation
from make_change_plane import make_change_plane
import imageio
import os


def scatter_plot(red_x, red_y, red_z, red_yaw, red_phi, blue_x, blue_y, blue_z, blue_yaw, blue_phi, episode_length, num_agent, num_landmark, total_episodes, change_num, save):
    images = [] # 用于收集所有回合的帧以制作总GIF
    
    # 微调双角
    t1=180
    t2=180
    scale = 0.2 # 无人机大小缩放
    zuobiuaolingyu=1.5 #坐标轴缩放

    # 预设颜色
    red_colors = ['#FF0000','#ff6a6a','#ff4e00','#FF7F50', '#BC8F8F','#ffae00','#ff8c00','#ff4500','#ff6347']
    blue_colors = ['#001eff','#4169E1', '#1E90FF','#00fff6', '#00CED1','#6600ff','#0000FF','#0000CD','#00008B']

    for episode_idx in range(total_episodes): # 外层循环遍历每个回合
        print(f"--- 正在绘制回合 {episode_idx + 1}/{total_episodes} ---")
        
        # 为每个回合创建一个新的图形和坐标轴
        fig = plt.figure(figsize=(10, 10),dpi=200)
        ax = fig.add_subplot(111, projection='3d')
        plt.ion() # 打开交互模式

        for step_idx in range(episode_length): # 内层循环遍历当前回合的每一步
            ax.clear() # 为新的一帧清除坐标轴
            
            # 重新设置坐标轴属性
            ax.set_xlim(-1 *zuobiuaolingyu * change_num, zuobiuaolingyu * change_num)
            ax.set_ylim(-1 *zuobiuaolingyu * change_num, zuobiuaolingyu * change_num)
            ax.set_zlim(-1 *zuobiuaolingyu * change_num, zuobiuaolingyu * change_num)
            ax.set_xlabel('X 轴')
            ax.set_ylabel('Y 轴')
            ax.set_zlabel('Z 轴')
            ax.set_title(f"回合: {episode_idx + 1}, 步数: {step_idx + 1}")

            # 绘制我方智能体
            for num_a in range(1, num_agent + 1):
                r_c = red_colors[num_a - 1]
                if step_idx > 0 and \
                   red_x[num_a][episode_idx, step_idx] == red_x[num_a][episode_idx, step_idx-1] and \
                   red_y[num_a][episode_idx, step_idx] == red_y[num_a][episode_idx, step_idx-1] and \
                   red_z[num_a][episode_idx, step_idx] == red_z[num_a][episode_idx, step_idx-1]:
                    r_c = '#2d2d2d'
                
                make_change_plane(ax,r_c , red_x[num_a][episode_idx, step_idx], red_y[num_a][episode_idx, step_idx], red_z[num_a][episode_idx, step_idx], math.degrees(red_yaw[num_a][episode_idx, step_idx])+t1, math.degrees(red_phi[num_a][episode_idx, step_idx])+t2, scale)
            
            # 绘制敌方地标
            for num_b in range(1, num_landmark + 1):
                b_c = blue_colors[num_b - 1]
                if step_idx > 0 and \
                   blue_x[num_b][episode_idx, step_idx] == blue_x[num_b][episode_idx, step_idx-1] and \
                   blue_y[num_b][episode_idx, step_idx] == blue_y[num_b][episode_idx, step_idx-1] and \
                   blue_z[num_b][episode_idx, step_idx] == blue_z[num_b][episode_idx, step_idx-1]:
                    b_c = '#2d2d2d'
                
                make_change_plane(ax, b_c, blue_x[num_b][episode_idx, step_idx], blue_y[num_b][episode_idx, step_idx], blue_z[num_b][episode_idx, step_idx], math.degrees(blue_yaw[num_b][episode_idx, step_idx])+t1, math.degrees(blue_phi[num_b][episode_idx, step_idx])+t2, scale)
            
            # 绘制当前回合内，直到当前步数的轨迹
            for i in range(1, num_agent + 1):
                ax.plot(red_x[i][episode_idx, 0:step_idx+1], red_y[i][episode_idx, 0:step_idx+1], red_z[i][episode_idx, 0:step_idx+1], color=red_colors[i - 1], linestyle="-", linewidth=1)
            for i in range(1, num_landmark + 1):
                ax.plot(blue_x[i][episode_idx, 0:step_idx+1], blue_y[i][episode_idx, 0:step_idx+1], blue_z[i][episode_idx, 0:step_idx+1], color=blue_colors[i - 1], linestyle="-", linewidth=1)
            
            plt.pause(0.01)
            
            # 为GIF收集帧
            if save[1]:
                fig.canvas.draw()
                image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
                image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                images.append(image)

        # 在一个回合的所有步数都绘制完毕后，关闭当前窗口
        plt.ioff()
        plt.close(fig)

    # 在所有回合循环结束后，保存最终的GIF
    if save[1] and images:
        os.makedirs('savelook', exist_ok=True)
        # 注意：duration是每帧之间的毫秒数，可调整以控制GIF速度
        imageio.mimsave('savelook/animation.gif', images, duration=100)
        print("GIF动画已保存到 savelook/animation.gif")

'''
    # 弄轨迹-第一版，只有轨迹
    # 轨迹颜色
    red_colors = ['#FF7F50', '#BC8F8F', '#FF0000']
    blue_colors = ['#4169E1', '#1E90FF', '#00CED1']
    for index in range(max_num):
        for i in range(1, num_agent+1):
            ax.plot(red_x[i][0:index], red_y[i][0:index], red_z[i][0:index], color=red_colors[i - 1], linestyle="-", linewidth=1)
                # ,label=f'Plane {i}')
        for i in range(1, num_landmark+1):
            ax.plot(blue_x[i][0:index], blue_y[i][0:index], blue_z[i][0:index], color=blue_colors[i - 1], linestyle="-", linewidth=1)
                # ,label=f'Plane {i}')

        # ani = animation.FuncAnimation(fig, frames=max_num,init_func=None , blit=True, interval=100)
        ax.legend(loc='upper left')
    plt.ioff()
    plt.show()
'''