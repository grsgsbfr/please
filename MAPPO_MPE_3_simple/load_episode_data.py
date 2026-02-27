import numpy as np
import matplotlib.pyplot as plt
from threeplotuav import scatter_plot
import os
from pathlib import Path

def load_episode_data(data_dir):
    """
    加载分文件夹保存的回合数据
    
    Args:
        data_dir: 数据目录路径，例如 'rundata3'
    
    Returns:
        dict: 包含所有回合数据的字典
    """
    data_dir = Path(data_dir)
    
    # 加载元数据
    num_agents = np.load(data_dir / "num_agents.npy", allow_pickle=True).item()
    num_landmarks = np.load(data_dir / "num_landmarks.npy", allow_pickle=True).item()
    episode_length = np.load(data_dir / "episode_length.npy", allow_pickle=True).item()
    saved_episodes_count = np.load(data_dir / "saved_episodes_count.npy", allow_pickle=True).item()
    
    # 尝试加载位置阈值参数（新版本支持）
    try:
        position_threshold = np.load(data_dir / "position_threshold.npy", allow_pickle=True).item()
        print(f"位置检测阈值: {position_threshold}")
    except FileNotFoundError:
        position_threshold = None
        print("未找到位置阈值参数，使用默认设置")
    
    print(f"加载数据从: {data_dir}")
    print(f"我方无人机数量: {num_agents}")
    print(f"敌方无人机数量: {num_landmarks}")
    print(f"每个回合最大步数: {episode_length}")
    print(f"保存的回合数: {saved_episodes_count}")
    
    # 准备数据存储字典
    red_x, red_y, red_z, red_yaw, red_phi = {}, {}, {}, {}, {}
    blue_x, blue_y, blue_z, blue_yaw, blue_phi = {}, {}, {}, {}, {}
    
    # 记录每个回合的实际长度
    episode_lengths = []
    
    # 加载每个回合的数据
    for episode_idx in range(saved_episodes_count):
        episode_dir = data_dir / f"episode_{episode_idx:03d}"
        
        if not episode_dir.exists():
            print(f"警告: 回合文件夹 {episode_dir} 不存在")
            continue
            
        # 加载我方无人机数据
        for i in range(num_agents):
            agent_place = np.load(episode_dir / f"agent_place_{i+1}.npy", allow_pickle=True)
            agent_theta = np.load(episode_dir / f"agent_theta_{i+1}.npy", allow_pickle=True)
            agent_phi = np.load(episode_dir / f"agent_phi_{i+1}.npy", allow_pickle=True)
            
            # 记录实际回合长度（以第一个智能体的数据为准）
            if i == 0:
                actual_episode_length = len(agent_place)
                episode_lengths.append(actual_episode_length)
                print(f"回合 {episode_idx}: 实际步数 = {actual_episode_length}")
            
            # 初始化字典（如果还没有）
            if i+1 not in red_x:
                red_x[i+1] = np.zeros((saved_episodes_count, episode_length))
                red_y[i+1] = np.zeros((saved_episodes_count, episode_length))
                red_z[i+1] = np.zeros((saved_episodes_count, episode_length))
                red_yaw[i+1] = np.zeros((saved_episodes_count, episode_length))
                red_phi[i+1] = np.zeros((saved_episodes_count, episode_length))
            
            # 填充数据
            red_x[i+1][episode_idx, :actual_episode_length] = agent_place[:, 0]
            red_y[i+1][episode_idx, :actual_episode_length] = agent_place[:, 1]
            red_z[i+1][episode_idx, :actual_episode_length] = agent_place[:, 2]
            red_yaw[i+1][episode_idx, :actual_episode_length] = agent_theta
            red_phi[i+1][episode_idx, :actual_episode_length] = agent_phi
        
        # 加载敌方无人机数据
        for i in range(num_landmarks):
            landmark_place = np.load(episode_dir / f"landmark_place_{i+1}.npy", allow_pickle=True)
            landmark_theta = np.load(episode_dir / f"landmark_theta_{i+1}.npy", allow_pickle=True)
            landmark_phi = np.load(episode_dir / f"landmark_phi_{i+1}.npy", allow_pickle=True)
            
            # 初始化字典（如果还没有）
            if i+1 not in blue_x:
                blue_x[i+1] = np.zeros((saved_episodes_count, episode_length))
                blue_y[i+1] = np.zeros((saved_episodes_count, episode_length))
                blue_z[i+1] = np.zeros((saved_episodes_count, episode_length))
                blue_yaw[i+1] = np.zeros((saved_episodes_count, episode_length))
                blue_phi[i+1] = np.zeros((saved_episodes_count, episode_length))
            
            # 填充数据
            blue_x[i+1][episode_idx, :actual_episode_length] = landmark_place[:, 0]
            blue_y[i+1][episode_idx, :actual_episode_length] = landmark_place[:, 1]
            blue_z[i+1][episode_idx, :actual_episode_length] = landmark_place[:, 2]
            blue_yaw[i+1][episode_idx, :actual_episode_length] = landmark_theta
            blue_phi[i+1][episode_idx, :actual_episode_length] = landmark_phi
    
    return {
        'red_x': red_x, 'red_y': red_y, 'red_z': red_z, 'red_yaw': red_yaw, 'red_phi': red_phi,
        'blue_x': blue_x, 'blue_y': blue_y, 'blue_z': blue_z, 'blue_yaw': blue_yaw, 'blue_phi': blue_phi,
        'episode_length': episode_length,
        'num_agents': num_agents,
        'num_landmarks': num_landmarks,
        'saved_episodes_count': saved_episodes_count,
        'episode_lengths': episode_lengths,
        'position_threshold': position_threshold
    }

def visualize_episode_data(data_dir, change_num=6, save=[1, 0]):
    """
    可视化分文件夹保存的回合数据
    
    Args:
        data_dir: 数据目录路径
        change_num: 可视化缩放因子
        save: [保存png, 保存gif] 选项
    """
    # 加载数据
    data = load_episode_data(data_dir)
    
    # 提取数据
    red_x = data['red_x']
    red_y = data['red_y']
    red_z = data['red_z']
    red_yaw = data['red_yaw']
    red_phi = data['red_phi']
    blue_x = data['blue_x']
    blue_y = data['blue_y']
    blue_z = data['blue_z']
    blue_yaw = data['blue_yaw']
    blue_phi = data['blue_phi']
    episode_length = data['episode_length']
    num_agents = data['num_agents']
    num_landmarks = data['num_landmarks']
    saved_episodes_count = data['saved_episodes_count']
    
    # 调用可视化函数
    scatter_plot(red_x, red_y, red_z, red_yaw, red_phi,
                 blue_x, blue_y, blue_z, blue_yaw, blue_phi,
                 episode_length, num_agents, num_landmarks, saved_episodes_count, change_num, save)

if __name__ == "__main__":
    # 使用示例
    data_dir = "rundata3"  # 修改为您的数据目录
    
    try:
        visualize_episode_data(data_dir)
    except FileNotFoundError as e:
        print(f"错误: 无法找到数据文件 - {e}")
        print(f"请确保 '{data_dir}' 目录存在并包含必要的 .npy 文件")
    except Exception as e:
        print(f"错误: {e}")
        print("请检查数据目录路径是否正确") 