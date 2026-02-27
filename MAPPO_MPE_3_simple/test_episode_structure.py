import numpy as np
import os
from pathlib import Path

def test_episode_structure(data_dir):
    """
    测试数据目录结构，检查所有文件是否存在且格式正确
    """
    data_dir = Path(data_dir)
    
    print(f"测试数据目录: {data_dir}")
    
    if not data_dir.exists():
        print(f"错误: 数据目录 {data_dir} 不存在")
        return
    
    # 检查元数据文件
    metadata_files = [
        "num_agents.npy",
        "num_landmarks.npy", 
        "episode_length.npy",
        "saved_episodes_count.npy"
    ]
    
    print(f"\n检查元数据文件:")
    for file in metadata_files:
        file_path = data_dir / file
        if file_path.exists():
            data = np.load(file_path, allow_pickle=True).item()
            print(f"  ✓ {file}: {data}")
        else:
            print(f"  ✗ {file}: 文件不存在")
    
    # 检查位置阈值文件（新版本支持）
    position_threshold_file = data_dir / "position_threshold.npy"
    if position_threshold_file.exists():
        threshold = np.load(position_threshold_file, allow_pickle=True).item()
        print(f"  ✓ position_threshold.npy: {threshold}")
    else:
        print(f"  - position_threshold.npy: 文件不存在（旧版本数据）")
    
    # 加载元数据
    try:
        num_agents = np.load(data_dir / "num_agents.npy", allow_pickle=True).item()
        num_landmarks = np.load(data_dir / "num_landmarks.npy", allow_pickle=True).item()
        episode_length = np.load(data_dir / "episode_length.npy", allow_pickle=True).item()
        saved_episodes_count = np.load(data_dir / "saved_episodes_count.npy", allow_pickle=True).item()
        
        print(f"\n数据统计:")
        print(f"  我方无人机数量: {num_agents}")
        print(f"  敌方无人机数量: {num_landmarks}")
        print(f"  每个回合最大步数: {episode_length}")
        print(f"  保存的回合数: {saved_episodes_count}")
        
        # 检查每个回合文件夹
        print(f"\n检查回合文件夹:")
        for episode_idx in range(saved_episodes_count):
            episode_dir = data_dir / f"episode_{episode_idx:03d}"
            
            if episode_dir.exists():
                print(f"  ✓ episode_{episode_idx:03d}/")
                
                # 检查我方无人机文件
                for i in range(num_agents):
                    agent_files = [
                        f"agent_place_{i+1}.npy",
                        f"agent_theta_{i+1}.npy", 
                        f"agent_phi_{i+1}.npy"
                    ]
                    
                    for file in agent_files:
                        file_path = episode_dir / file
                        if file_path.exists():
                            data = np.load(file_path, allow_pickle=True)
                            print(f"    ✓ {file}: shape={data.shape}")
                        else:
                            print(f"    ✗ {file}: 文件不存在")
                
                # 检查敌方无人机文件
                for i in range(num_landmarks):
                    landmark_files = [
                        f"landmark_place_{i+1}.npy",
                        f"landmark_theta_{i+1}.npy",
                        f"landmark_phi_{i+1}.npy"
                    ]
                    
                    for file in landmark_files:
                        file_path = episode_dir / file
                        if file_path.exists():
                            data = np.load(file_path, allow_pickle=True)
                            print(f"    ✓ {file}: shape={data.shape}")
                        else:
                            print(f"    ✗ {file}: 文件不存在")
                
                # 显示回合实际长度
                try:
                    agent_place_file = episode_dir / "agent_place_1.npy"
                    if agent_place_file.exists():
                        agent_place_data = np.load(agent_place_file, allow_pickle=True)
                        actual_length = len(agent_place_data)
                        print(f"    实际回合长度: {actual_length} 步")
                except Exception as e:
                    print(f"    无法确定回合长度: {e}")
            else:
                print(f"  ✗ episode_{episode_idx:03d}/: 文件夹不存在")
        
        print(f"\n测试完成!")
        
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    # 测试数据目录
    data_dir = "rundata3"  # 修改为您的数据目录
    
    if os.path.exists(data_dir):
        test_episode_structure(data_dir)
    else:
        print(f"错误: 数据目录 '{data_dir}' 不存在")
        print("请确保数据目录路径正确，或者先运行训练脚本生成数据") 