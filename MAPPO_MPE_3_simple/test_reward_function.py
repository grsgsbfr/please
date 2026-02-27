#!/usr/bin/env python3
"""
测试修改后的奖励函数
"""

import sys
import os
import numpy as np
#用于测试奖励函数是否合理！！！！！！！！！！！！！！！！
# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'on-policy-main'))

from onpolicy.envs.mpe.scenarios.simple_spread import Scenario

class MockArgs:
    """模拟参数类"""
    def __init__(self):
        self.num_agents = 2
        self.num_landmarks = 3
        self.episode_length = 25

def test_reward_function():
    """测试奖励函数"""
    print("=== 测试修改后的奖励函数 ===\n")
    
    # 创建场景
    scenario = Scenario()
    args = MockArgs()
    world = scenario.make_world(args)
    
    # 测试场景1：初始状态（无损失）
    print("测试场景1：初始状态")
    print(f"我方无人机数量: {world.num_agents}")
    print(f"敌方无人机数量: {world.num_landmarks}")
    
    # 模拟初始状态的奖励
    world.change_agent = 0
    world.change_landmark = 0
    
    for agent in world.agents:
        reward = scenario.reward(agent, world)
        print(f"初始状态奖励: {reward:.2f}")
        break
    
    print("\n" + "="*50 + "\n")
    
    # 测试场景2：击毁一个敌方无人机
    print("测试场景2：击毁一个敌方无人机")
    world.landmarks[0].state.life = 0  # 击毁一个敌方
    
    for agent in world.agents:
        reward = scenario.reward(agent, world)
        print(f"击毁一个敌方后的奖励: {reward:.2f}")
        break
    
    print("\n" + "="*50 + "\n")
    
    # 测试场景3：损失一个我方无人机
    print("测试场景3：损失一个我方无人机")
    world.agents[0].state.life = 0  # 损失一个我方
    
    for agent in world.agents:
        if agent.state.life == 1:  # 只测试存活的智能体
            reward = scenario.reward(agent, world)
            print(f"损失一个我方后的奖励: {reward:.2f}")
            break
    
    print("\n" + "="*50 + "\n")
    
    # 测试场景4：重置并测试距离奖励
    print("测试场景4：距离对奖励的影响")
    scenario.reset_world(world)  # 重置世界
    
    # 将我方无人机移动到不同距离
    original_pos = world.agents[0].state.p_pos.copy()
    
    # 距离较远
    world.agents[0].state.p_pos = np.array([-10.0, -10.0, 0.0])
    reward_far = scenario.reward(world.agents[0], world)
    
    # 距离较近
    world.agents[0].state.p_pos = np.array([3.0, 3.0, 0.0])
    reward_near = scenario.reward(world.agents[0], world)
    
    print(f"距离较远时的奖励: {reward_far:.2f}")
    print(f"距离较近时的奖励: {reward_near:.2f}")
    print(f"接近敌方的奖励差异: {reward_near - reward_far:.2f}")
    
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_reward_function() 