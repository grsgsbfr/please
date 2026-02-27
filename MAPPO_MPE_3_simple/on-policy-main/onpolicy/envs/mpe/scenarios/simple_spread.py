import math
from scipy.optimize import linear_sum_assignment
import numpy as np
from onpolicy.envs.mpe.core import World, Agent, Landmark
from onpolicy.envs.mpe.scenario import BaseScenario

"""
Modified Reward Mechanism for Convergence:
1. Kill Angle: Widened to 90 degrees (pi/2) to facilitate early learning.
2. Alignment Reward: Significantly increased weight (0.1 -> 5.0) and range.
3. Spawns: Randomized.
4. Scaling: Applied to prevent gradient explosion.
"""


class Scenario(BaseScenario):
    def make_world(self, args):
        world = World()
        world.world_length = args.episode_length
        world.end_agent = []
        world.dim_c = 2
        world.num_agents = args.num_agents
        world.num_landmarks = args.num_landmarks
        world.collaborative = True
        world.agents = [Agent() for i in range(world.num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.collide = False
            agent.silent = True
            agent.size = 0.15
        world.landmarks = [Landmark() for i in range(world.num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = 'landmark %d' % i
            landmark.collide = False
            landmark.movable = False
        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.assign_agent_colors()
        world.assign_landmark_colors()
        agent_place = []
        landmark_place = []

        # Randomized Spawns (Crucial for convergence)
        for agent in world.agents:
            agent.state.p_pos = np.random.uniform(low=[-6, -6, 0], high=[-4, -4, 2], size=(3,))
            agent_place.append(agent.state.p_pos)
            agent.state.theta = np.random.uniform(0, math.pi / 4)
            agent.state.phi = np.random.uniform(0, math.pi / 4)
            agent.state.p_vel = np.ones(world.dim_p) * 0.03 * 4
            agent.state.p_vel[1:] = 0
            agent.state.life = 1
            agent.state.c = np.zeros(world.dim_c)

        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = np.random.uniform(low=[4, 4, 0], high=[6, 6, 2], size=(3,))
            landmark_place.append(landmark.state.p_pos)
            landmark.state.p_vel = np.zeros(world.dim_p)
            landmark.state.theta = np.random.uniform(-3 * math.pi / 4, -math.pi / 2)
            landmark.state.phi = np.random.uniform(-3 * math.pi / 4, -math.pi / 2)
            landmark.state.life = 1

        # if world.num_agents < 2:
        #     raise ValueError(f"Requires at least 2 agents, found: {world.num_agents}")
        # if world.num_landmarks < 3:
        #     raise ValueError(f"Requires at least 3 landmarks, found: {world.num_landmarks}")

        world.end_agent = []
        # 以轮询方式为每个地标自动分配一个追踪的智能体（动态适配智能体数量）
        for i in range(world.num_landmarks):
            world.end_agent.append(world.agents[i % world.num_agents])

        # world.end_agent = []
        # world.end_agent.append(world.agents[0])
        # world.end_agent.append(world.agents[1])
        # world.end_agent.append(world.agents[1])
        #
        # if world.num_landmarks > 3:
        #     for i in range(3, world.num_landmarks):
        #         world.end_agent.append(world.agents[i % world.num_agents])

    def benchmark_data(self, agent, world):
        rew = 0
        collisions = 0
        occupied_landmarks = 0
        min_dists = 0
        for l in world.landmarks:
            dists = [np.sqrt(np.sum(np.square(a.state.p_pos - l.state.p_pos)))
                     for a in world.agents]
            min_dists += min(dists)
            rew -= min(dists)
            if min(dists) < 0.1:
                occupied_landmarks += 1
        if agent.collide:
            for a in world.agents:
                if self.is_collision(a, agent):
                    rew -= 1
                    collisions += 1
        return (rew, collisions, min_dists, occupied_landmarks)

    def is_collision(self, agent1, agent2):
        delta_pos = agent2.state.p_pos - agent1.state.p_pos
        if delta_pos[0] == 0 and delta_pos[1] == 0 and delta_pos[2] == 0:
            delta_pos += 1e-8  # Simplified noise addition
        fanshu_delta_pos = np.linalg.norm(delta_pos)

        # Calculate Angle
        # Note: dot product of (dx, dy, dz) and the orientation vector
        orientation_vec = np.array([
            math.cos(agent1.state.theta) * math.cos(agent1.state.phi),
            math.cos(agent1.state.phi) * math.sin(agent1.state.theta),
            math.sin(agent1.state.phi)
        ])

        # Clip to prevent numerical errors (acos domain error)
        cos_alpha = np.clip(np.dot(delta_pos, orientation_vec) / fanshu_delta_pos, -1.0, 1.0)
        alpha = math.acos(cos_alpha)

        dist_min = 1

        # [OPTIMIZATION 1] Widen the kill angle
        # Old: jiao = math.pi/4 (45 degrees) - Too hard for beginners
        # New: 90 degrees. This drastically increases the probability of a random kill.
        jiao = math.pi / 2

        return True if (fanshu_delta_pos <= dist_min and alpha <= jiao) else False

    def calculate_reward(self, m, n, a, b, x, y):
        # Base reward calculation (unchanged)
        total_reward = 0
        defeated_enemies = n - x
        for i in range(defeated_enemies):
            total_reward += (i + 1) * 5

        total_penalty = 0
        lost_allies = m - a
        for i in range(lost_allies):
            total_penalty += (i + 1) * 8

        final_reward = total_reward - total_penalty
        return final_reward

    def reward(self, agent, world):
        rew = 0
        landmark_num = 0
        agent_num = 0

        for i in world.agents:
            if i.state.life == 1:
                agent_num += 1
        for j in world.landmarks:
            if j.state.life == 1:
                landmark_num += 1

        # 1. Base Win/Loss Reward
        base_reward = self.calculate_reward(world.num_agents, world.num_landmarks, agent_num, world.change_agent,
                                            landmark_num, world.change_landmark)
        rew += base_reward

        # 2. Kill Reward
        destroyed_enemies = world.num_landmarks - landmark_num
        enemy_kill_reward = destroyed_enemies * 50.0
        rew += enemy_kill_reward

        # 3. Loss Penalty
        lost_agents = world.num_agents - agent_num
        agent_loss_penalty = lost_agents * 30.0
        rew -= agent_loss_penalty

        # 4. Step Penalty
        step_penalty = agent_num * 0.1
        rew -= step_penalty

        # 5. Distance Reward (Approach)
        distance_reward = 0
        for agent_idx, agent in enumerate(world.agents):
            if agent.state.life == 1:
                min_distance_to_enemy = float('inf')
                for landmark in world.landmarks:
                    if landmark.state.life == 1:
                        distance = np.linalg.norm(agent.state.p_pos - landmark.state.p_pos)
                        min_distance_to_enemy = min(min_distance_to_enemy, distance)

                if min_distance_to_enemy != float('inf'):
                    # Keep the higher cap (20.0) to ensure gradient exists at spawn distance
                    max_penalty = 20.0
                    distance_penalty = min(min_distance_to_enemy * 0.5, max_penalty)
                    distance_reward -= distance_penalty

        rew += distance_reward

        # 6. Alignment Reward (Aiming)
        alignment_reward = 0
        for agent in world.agents:
            if agent.state.life == 1:
                for landmark in world.landmarks:
                    if landmark.state.life == 1:
                        d_vec = landmark.state.p_pos - agent.state.p_pos
                        dist = np.linalg.norm(d_vec)

                        if dist > 0:
                            d_norm = d_vec / dist
                            agent_face = np.array([
                                math.cos(agent.state.theta) * math.cos(agent.state.phi),
                                math.sin(agent.state.theta) * math.cos(agent.state.phi),
                                math.sin(agent.state.phi)
                            ])
                            alignment = np.dot(d_norm, agent_face)

                            # [OPTIMIZATION 2] Increase weight and distance check
                            # - Increased range to 15.0 (since spawn dist is ~14, they need guidance immediately)
                            # - Increased weight to 5.0 (comparable to distance penalty, so aiming is prioritized)
                            # if dist < 15.0:
                            #     alignment_reward += max(0, alignment) * 5.0
                            if alignment > 0:
                                alignment_reward += (alignment ** 3) * 5.0
        rew += alignment_reward

        rew = np.clip(rew, -20.0, 50.0)

        # 7. Global Scaling
        # Prevents gradients from exploding due to values like -1000
        rew = rew * 0.01
        return rew

    def observation(self, agent, world):
        # get positions of all entities in this agent's reference frame
        # 获取观测，agent是自己，entity是敌人，other是友军
        entity_pos = []
        '''
        # 单αβ角'''
        entity_pos_alpha = []
        entity_pos_beta = []

        # 三αβ角
        entity_pos_alpha1 = []
        entity_pos_beta1 = []
        entity_pos_alpha2 = []
        entity_pos_beta2 = []
        entity_pos_alpha3 = []
        entity_pos_beta3 = []

        for entity in world.landmarks:  # world.entities:获取敌人的信息
            if entity.state.life == 1:
                a = entity.state.p_pos - agent.state.p_pos
                a1 = np.linalg.norm(a)
                entity_pos.append(a1)
                ''''''
                if a[0] == 0 and a[1] == 0 and a[2] == 0:
                    a[0] += 0.00000001
                    a[1] += 0.00000001
                    a[2] += 0.00000001
                # 改三维主要是把dot里面a和表示速度的向量内积就行了
                # 单αβ角
                epsilon = 1e-8
                if abs(a1) < epsilon:
                    cos_alpha = 0
                    cos_beta = 0
                else:
                    cos_alpha = np.round(np.dot(a, (math.cos(agent.state.theta) * math.cos(agent.state.phi),
                                                    math.cos(agent.state.phi) * math.sin(agent.state.theta),
                                                    math.sin(agent.state.phi))) / a1, decimals=4)
                    cos_beta = np.round(np.dot(a, (math.cos(entity.state.theta) * math.cos(entity.state.phi),
                                                   math.cos(entity.state.phi) * math.sin(entity.state.theta),
                                                   math.sin(entity.state.phi))) / a1, decimals=4)
                entity_pos_alpha.append(math.acos(np.clip(cos_alpha, -1.0, 1.0)))
                entity_pos_beta.append(math.acos(np.clip(cos_beta, -1.0, 1.0)))

                # 三αβ角
                a_xoy = np.array([a[0], a[1]])
                a_xoz = np.array([a[0], a[2]])
                a_yoz = np.array([a[1], a[2]])
                # 需要两两判0，万一两个0+一个非0，那样也会出错
                if a_xoy[0] == 0 and a_xoy[1] == 0:
                    a_xoy[0] += 0.00000001
                    a_xoy[1] += 0.00000001
                if a_xoz[0] == 0 and a_xoz[1] == 0:
                    a_xoz[0] += 0.00000001
                    a_xoz[1] += 0.00000001
                if a_yoz[0] == 0 and a_yoz[1] == 0:
                    a_yoz[0] += 0.00000001
                    a_yoz[1] += 0.00000001

                # 三αβ角-按照角度定义-phi是与xoy夹角
                e_p_a1 = math.acos(np.round(np.dot(a_xoy, (math.cos(agent.state.theta) * math.cos(agent.state.phi),
                                                           math.cos(agent.state.phi) * math.sin(
                                                               agent.state.theta))) / np.linalg.norm(a_xoy), 4))
                e_p_a2 = math.acos(np.round(np.dot(a_xoz, (
                    math.cos(agent.state.theta) * math.cos(agent.state.phi),
                    math.sin(agent.state.phi))) / np.linalg.norm(
                    a_xoz), 4))
                e_p_a3 = math.acos(np.round(np.dot(a_yoz, (
                    math.sin(agent.state.theta) * math.cos(agent.state.phi),
                    math.sin(agent.state.phi))) / np.linalg.norm(
                    a_yoz), 4))
                e_p_b1 = math.acos(np.round(np.dot(a_xoy, (math.cos(entity.state.theta) * math.cos(entity.state.phi),
                                                           math.cos(entity.state.phi) * math.sin(
                                                               entity.state.theta))) / np.linalg.norm(a_xoy), 4))
                e_p_b2 = math.acos(np.round(np.dot(a_xoz, (math.cos(entity.state.theta) * math.cos(entity.state.phi),
                                                           math.sin(entity.state.phi))) / np.linalg.norm(a_xoz), 4))

                e_p_b3 = math.acos(np.round(np.dot(a_yoz, (math.sin(entity.state.theta) * math.cos(entity.state.phi),
                                                           math.sin(entity.state.phi))) / np.linalg.norm(a_yoz), 4))

                # 叠加三角
                entity_pos_alpha1.append(e_p_a1)
                entity_pos_beta1.append(e_p_b1)
                entity_pos_alpha2.append(e_p_a2)
                entity_pos_beta2.append(e_p_b2)
                entity_pos_alpha3.append(e_p_a3)
                entity_pos_beta3.append(e_p_b3)
            else:
                entity_pos.append(0)
                ''''''
                # 单αβ角
                entity_pos_alpha.append(0)
                entity_pos_beta.append(0)

                # 三αβ角
                entity_pos_alpha1.append(0)
                entity_pos_beta1.append(0)
                entity_pos_alpha2.append(0)
                entity_pos_beta2.append(0)
                entity_pos_alpha3.append(0)
                entity_pos_beta3.append(0)
        # entity colors
        entity_color = []
        for entity in world.landmarks:  # world.entities:
            entity_color.append(entity.color)
        # communication of all other agents
        other_pos = []
        ''''''
        # 单αβ角
        other_pos_alpha = []
        other_pos_beta = []

        # 三αβ角
        other_pos_alpha1 = []
        other_pos_beta1 = []
        other_pos_alpha2 = []
        other_pos_beta2 = []
        other_pos_alpha3 = []
        other_pos_beta3 = []

        for other in world.agents:  # 获取智能体的信息
            if other is agent:
                continue
            if other.state.life == 1:
                b = other.state.p_pos - agent.state.p_pos
                b1 = np.linalg.norm(b)
                other_pos.append(b1)
                ''''''
                # 单αβ角
                epsilon = 1e-8
                if abs(b1) < epsilon:
                    cos_alpha = 0
                    cos_beta = 0
                else:
                    cos_alpha = np.round(np.dot(b, (math.cos(agent.state.theta) * math.cos(agent.state.phi),
                                                    math.cos(agent.state.phi) * math.sin(agent.state.theta),
                                                    math.sin(agent.state.phi))) / b1, 4)
                    cos_beta = np.round(np.dot(b, (math.cos(other.state.theta) * math.cos(other.state.phi),
                                                   math.cos(other.state.phi) * math.sin(other.state.theta),
                                                   math.sin(other.state.phi))) / b1, 4)
                other_pos_alpha.append(math.acos(np.clip(cos_alpha, -1.0, 1.0)))
                other_pos_beta.append(math.acos(np.clip(cos_beta, -1.0, 1.0)))

                # 三αβ角
                b_xoy = np.array([b[0], b[1]])
                b_xoz = np.array([b[0], b[2]])
                b_yoz = np.array([b[1], b[2]])
                # 需要两两判0，万一两个0+一个非0，那样也会出错
                if b_xoy[0] == 0 and b_xoy[1] == 0:
                    b_xoy[0] += 0.00000001
                    b_xoy[1] += 0.00000001
                if b_xoz[0] == 0 and b_xoz[1] == 0:
                    b_xoz[0] += 0.00000001
                    b_xoz[1] += 0.00000001
                if b_yoz[0] == 0 and b_yoz[1] == 0:
                    b_yoz[0] += 0.00000001
                    b_yoz[1] += 0.00000001
                # 三αβ角-按照角度定义-phi是与xoy夹角
                o_p_a1_val = np.round(np.dot((math.cos(agent.state.theta) * math.cos(agent.state.phi),
                                              math.cos(agent.state.phi) * math.sin(agent.state.theta)),
                                             b_xoy) / np.linalg.norm(b_xoy), 4)
                o_p_a1 = math.acos(np.clip(o_p_a1_val, -1.0, 1.0))
                o_p_a2_val = np.round(
                    np.dot((math.cos(agent.state.theta) * math.cos(agent.state.phi), math.sin(agent.state.phi)),
                           b_xoz) / np.linalg.norm(b_xoz), 4)
                o_p_a2 = math.acos(np.clip(o_p_a2_val, -1.0, 1.0))
                o_p_a3_val = np.round(
                    np.dot((math.sin(agent.state.theta) * math.cos(agent.state.phi), math.sin(agent.state.phi)),
                           b_yoz) / np.linalg.norm(b_yoz), 4)
                o_p_a3 = math.acos(np.clip(o_p_a3_val, -1.0, 1.0))
                o_p_b1_val = np.round(np.dot((math.cos(other.state.theta) * math.cos(other.state.phi),
                                              math.cos(other.state.phi) * math.sin(other.state.theta)),
                                             b_xoy) / np.linalg.norm(b_xoy), 4)
                o_p_b1 = math.acos(np.clip(o_p_b1_val, -1.0, 1.0))
                o_p_b2_val = np.round(
                    np.dot((math.cos(other.state.theta) * math.cos(other.state.phi), math.sin(other.state.phi)),
                           b_xoz) / np.linalg.norm(b_xoz), 4)
                o_p_b2 = math.acos(np.clip(o_p_b2_val, -1.0, 1.0))
                o_p_b3_val = np.round(
                    np.dot((math.sin(other.state.theta) * math.cos(other.state.phi), math.sin(other.state.phi)),
                           b_yoz) / np.linalg.norm(b_yoz), 4)
                o_p_b3 = math.acos(np.clip(o_p_b3_val, -1.0, 1.0))

                # 添加角
                other_pos_alpha1.append(o_p_a1)
                other_pos_beta1.append(o_p_b1)
                other_pos_alpha2.append(o_p_a2)
                other_pos_beta2.append(o_p_b2)
                other_pos_alpha3.append(o_p_a3)
                other_pos_beta3.append(o_p_b3)

            else:
                other_pos.append(0)
                ''''''
                # 单αβ角
                other_pos_alpha.append(0)
                other_pos_beta.append(0)

                # 三αβ角
                other_pos_alpha1.append(0)
                other_pos_beta1.append(0)
                other_pos_alpha2.append(0)
                other_pos_beta2.append(0)
                other_pos_alpha3.append(0)
                other_pos_beta3.append(0)
        # 获取存活信息
        entity_life = []
        agents_life = []
        for l in world.landmarks:
            entity_life.append(l.state.life)
        for a in world.agents:
            agents_life.append(a.state.life)
        # 合并观测
        if agent.state.life == 1:

            obs = np.concatenate([[agent.state.p_pos[0], agent.state.p_pos[1], agent.state.p_pos[2], agent.state.theta,
                                   agent.state.phi]]  # 智能体自己位置三个数，θ φ角
                                 + [[agent.state.p_vel[0], agent.state.p_vel[1],
                                     agent.state.p_vel[2]]]  # 智能体自己速度，三维坐标表示的
                                 + [other_pos] + [other_pos_alpha] + [other_pos_beta] + [other_pos_alpha1] + [
                                     other_pos_beta1] + [other_pos_alpha2] + [other_pos_beta2] + [other_pos_alpha3] + [
                                     other_pos_beta3]  # 友军的位置（已经是三维序列了，和上面一样），友军αβ
                                 + [entity_pos] + [entity_pos_alpha] + [entity_pos_beta] + [entity_pos_alpha1] + [
                                     entity_pos_beta1] + [entity_pos_alpha2] + [entity_pos_beta2] + [
                                     entity_pos_alpha3] + [entity_pos_beta3]  # 敌军的位置（已经是三维序列了，和上面一样），敌军αβ
                                 + [agents_life] + [entity_life])  # 双方存活状态

        else:
            # 死亡智能体返回全零观测，但维度与存活智能体相同
            # 根据实际观测维度49，创建相同长度的零数组
            # obs = np.zeros(49)
            # 动态计算维度，防止修改人数后再次报错
            # 本体(8) + 友军(9*(n-1)) + 敌军(9*m) + 存活状态(n+m)
            n_agents = len(world.agents)
            n_landmarks = len(world.landmarks)
            dim_obs = 8 + 9 * (n_agents - 1) + 9 * n_landmarks + (n_agents + n_landmarks)
            obs = np.zeros(dim_obs)

        # [CRITICAL] Sanitize observations
        obs = np.nan_to_num(obs)
        return obs