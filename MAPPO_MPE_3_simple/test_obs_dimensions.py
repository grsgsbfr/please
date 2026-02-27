#!/usr/bin/env python
import sys
import os
import numpy as np

# 添加项目根目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'on-policy-main'))

from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.config import get_config

def test_observation_dimensions():
    """测试simple_spread场景的观测维度"""
    
    # 获取默认配置
    parser = get_config()
    
    # 创建环境配置
    args = parser.parse_args([])
    args.scenario_name = 'simple_spread'
    args.num_agents = 2
    args.num_landmarks = 3
    
    # 创建环境
    env = MPEEnv(args)
    
    # 重置环境获取观测
    obs_n = env.reset()
    
    print("=" * 50)
    print("simple_spread场景观测维度测试")
    print("=" * 50)
    
    print(f"智能体数量: {args.num_agents}")
    print(f"地标数量: {args.num_landmarks}")
    print(f"观测空间维度: {env.observation_space[0].shape}")
    
    # 分析每个智能体的观测维度
    for i, obs in enumerate(obs_n):
        print(f"智能体 {i} 观测维度: {len(obs)}")
        print(f"智能体 {i} 观测内容: {obs}")
        
    # 手动计算期望的观测维度
    print("\n手动计算期望的观测维度:")
    print("自身位置和角度: 5维")
    print("自身速度: 3维")
    print(f"其他智能体位置: {args.num_agents - 1}维")
    print(f"其他智能体角度信息: {(args.num_agents - 1) * 9}维")
    print(f"地标位置: {args.num_landmarks}维")
    print(f"地标角度信息: {args.num_landmarks * 9}维")
    print(f"智能体存活状态: {args.num_agents}维")
    print(f"地标存活状态: {args.num_landmarks}维")
    
    expected_dim = 5 + 3 + (args.num_agents - 1) + (args.num_agents - 1) * 9 + args.num_landmarks + args.num_landmarks * 9 + args.num_agents + args.num_landmarks
    print(f"期望总维度: {expected_dim}")
    
    # 验证所有智能体的观测维度是否相同
    obs_dims = [len(obs) for obs in obs_n]
    print(f"实际观测维度: {obs_dims}")
    
    if len(set(obs_dims)) == 1:
        print("✓ 所有智能体的观测维度相同")
    else:
        print("✗ 智能体的观测维度不一致")
        
    # 测试环境步进
    print("\n测试环境步进...")
    try:
        actions = [env.action_space[i].sample() for i in range(args.num_agents)]
        obs_n, rewards, dones, infos = env.step(actions)
        print("✓ 环境步进成功")
        
        # 检查步进后的观测维度
        obs_dims_after = [len(obs) for obs in obs_n]
        print(f"步进后观测维度: {obs_dims_after}")
        
        if len(set(obs_dims_after)) == 1:
            print("✓ 步进后所有智能体的观测维度相同")
        else:
            print("✗ 步进后智能体的观测维度不一致")
            
    except Exception as e:
        print(f"✗ 环境步进失败: {e}")

if __name__ == "__main__":
    test_observation_dimensions() 