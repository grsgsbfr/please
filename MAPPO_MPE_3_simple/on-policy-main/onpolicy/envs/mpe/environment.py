import math
import gym
from gym import spaces
import numpy as np
from .multi_discrete import MultiDiscrete

# update bounds to center around agent
cam_range = 10


# environment for all agents in the multiagent world
# currently code assumes that no agents will be created/destroyed at runtime!
class MultiAgentEnv(gym.Env):
    metadata = {
        'render.modes': ['human', 'rgb_array']
    }

    def __init__(self, world, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, post_step_callback=None,
                 shared_viewer=True, discrete_action=True):

        self.world = world
        self.world_length = self.world.world_length
        self.current_step = 0
        self.agents = self.world.policy_agents
        self.landmarks = self.world.landmarks
        # set required vectorized gym env property
        self.n = len(world.policy_agents)
        # scenario callbacks
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback

        self.post_step_callback = post_step_callback

        # environment parameters
        # self.discrete_action_space = True
        self.discrete_action_space = discrete_action

        # if true, action is a number 0...N, otherwise action is a one-hot N-dimensional vector
        self.discrete_action_input = False
        # if true, even the action is continuous, action will be performed discretely
        self.force_discrete_action = world.discrete_action if hasattr(
            world, 'discrete_action') else False
        # in this env, force_discrete_action == Falsebecause world do not have discrete_action

        # if true, every agent has the same reward
        self.shared_reward = world.collaborative if hasattr(
            world, 'collaborative') else False
        self.enemy_movement_enabled = False   # 2025.12.18
        # self.shared_reward = False
        self.time = 0

        # configure spaces
        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []
        share_obs_dim = 0
        for agent in self.agents:
            total_action_space = []

            # physical action space
            if agent.movable:
                if self.discrete_action_space:
                    u_action_space = spaces.Discrete(27)
                else:
                    u_action_space = spaces.Box(low=-agent.u_range, high=+agent.u_range, shape=(world.dim_p,),
                                                dtype=np.float32)  # [-1,1]
                total_action_space.append(u_action_space)

            # communication action space
            if not agent.silent:  # 没运行
                if self.discrete_action_space:
                    c_action_space = spaces.Discrete(world.dim_c)
                else:
                    c_action_space = spaces.Box(low=0.0, high=1.0, shape=(world.dim_c,), dtype=np.float32)  # [0,1]
                total_action_space.append(c_action_space)

            # total action space
            if len(total_action_space) > 1:  # 没运行，直接elese
                # all action spaces are discrete, so simplify to MultiDiscrete action space
                if all([isinstance(act_space, spaces.Discrete) for act_space in total_action_space]):
                    act_space = MultiDiscrete(
                        [[0, act_space.n - 1] for act_space in total_action_space])
                else:
                    act_space = spaces.Tuple(total_action_space)
                self.action_space.append(act_space)
            else:  # 直接这里
                self.action_space.append(total_action_space[0])

            # observation space
            obs_dim = len(observation_callback(agent, self.world))
            share_obs_dim += obs_dim
            self.observation_space.append(spaces.Box(
                low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32))  # [-inf,inf]
            agent.action.c = np.zeros(self.world.dim_c)

        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=+np.inf, shape=(share_obs_dim,), dtype=np.float32) for _ in range(self.n)]

        # rendering
        self.shared_viewer = shared_viewer
        if self.shared_viewer:
            self.viewers = [None]
        else:
            self.viewers = [None] * self.n
        self._reset_render()

    def enable_enemy_movement(self):  # 2025.12.18
        self.enemy_movement_enabled = True

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    # step  this is  env.step()
    def step(self, action_n):
        self.current_step += 1
        obs_n = []
        reward_n = []
        done_n = []
        info_n = []
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        self.world.step()  # core.step()
        # record observation for each agent

        for i, agent in enumerate(self.agents):
            obs_n.append(self._get_obs(agent))
            reward_n.append([self._get_reward(agent)])
            done_n.append(self._get_done(agent))
            info = {'individual_reward': self._get_reward(agent)}
            env_info = self._get_info(agent)
            if 'fail' in env_info.keys():
                info['fail'] = env_info['fail']
            info_n.append(info)

        # --------------------------------------------------------
        # [MODIFICATION] Enforce Curriculum Learning
        # Enemy movement and tracking only runs if flag is True
        # --------------------------------------------------------
        if self.enemy_movement_enabled:     #2025.12.18
            for index_num, i in enumerate(self.landmarks):
                if i.state.life == 1:
                    update_freq = 10
                    if self.current_step % update_freq == 0:  # 减少敌方无人机的更新频率
                        if self.world.end_agent[index_num].state.life == 1:
                            pass
                        else:
                            for i_agent in self.world.agents:
                                if i_agent.state.life == 1:
                                    self.world.end_agent[index_num] = i_agent

                        # 计算三维空间中的方向向量
                        dx = self.world.end_agent[index_num].state.p_pos[0] - i.state.p_pos[0]
                        dy = self.world.end_agent[index_num].state.p_pos[1] - i.state.p_pos[1]
                        dz = self.world.end_agent[index_num].state.p_pos[2] - i.state.p_pos[2]
                        # 计算方位角和俯仰角
                        azimuth = math.atan2(dy, dx)
                        hypotenuse = math.sqrt(dx ** 2 + dy ** 2)  # 根号下x平方+y平方
                        pitch = math.atan2(dz, hypotenuse)

                        # 在敌方无人机的角度中增加噪声
                        noise_level = 0.2
                        azimuth += np.random.normal(0, noise_level)
                        pitch += np.random.normal(0, noise_level)

                        # 调整角度以使智能体朝向目标方向
                        # 这里假设 landmark.state.theta 是方位角，landmark.state.phi 是俯仰角
                        if abs(i.state.theta - azimuth) > 0.1:
                            if i.state.theta < azimuth:
                                i.state.p_vel[1] += math.pi / 24
                            else:
                                i.state.p_vel[1] -= math.pi / 24

                            if i.state.p_vel[1] < -math.pi / 12:
                                i.state.p_vel[1] = -math.pi / 12
                            if i.state.p_vel[1] > math.pi / 12:
                                i.state.p_vel[1] = math.pi / 12

                        i.state.theta += i.state.p_vel[1]
                        i.state.theta = math.fmod(i.state.theta, (2 * math.pi))

                        # 同理，调整俯仰角
                        if abs(i.state.phi - pitch) > 0.1:
                            if i.state.phi < pitch:
                                i.state.p_vel[2] += math.pi / 24
                            else:
                                i.state.p_vel[2] -= math.pi / 24

                            if i.state.p_vel[2] < -math.pi / 12:
                                i.state.p_vel[2] = -math.pi / 12
                            if i.state.p_vel[2] > math.pi / 12:
                                i.state.p_vel[2] = math.pi / 12

                        i.state.phi += i.state.p_vel[2]
                        i.state.phi = math.fmod(i.state.phi, (2 * math.pi))

                    # 更新三维位置
                    i.state.p_pos[0] += 0.02 * 4 * math.cos(i.state.theta) * math.cos(i.state.phi)
                    i.state.p_pos[1] += 0.02 * 4 * math.sin(i.state.theta) * math.cos(i.state.phi)
                    i.state.p_pos[2] += 0.02 * 4 * math.sin(i.state.phi)

        # all agents get total reward in cooperative case, if shared reward, all agents have the same reward, and reward is sum
        reward = np.sum(reward_n) / self.n
        if self.shared_reward:
            reward_n = [[reward]] * self.n

        if self.post_step_callback is not None:
            self.post_step_callback(self.world)

        # return obs_n, reward_n, done_n, info_n,self.agents[0].state.p_pos,self.agents[0].state.theta,self.agents[1].state.p_pos,self.agents[1].state.theta,self.agents[2].state.p_pos,self.agents[2].state.theta,self.landmarks[0].state.p_pos,self.landmarks[0].state.theta,self.landmarks[1].state.p_pos,self.landmarks[1].state.theta,self.landmarks[2].state.p_pos,self.landmarks[2].state.theta
        return obs_n, reward_n, done_n, info_n

    def reset(self):
        self.current_step = 0
        # reset world
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents

        for agent in self.agents:
            obs_n.append(self._get_obs(agent))

        return obs_n

    # get info used for benchmarking
    def _get_info(self, agent):
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    # get observation for a particular agent
    def _get_obs(self, agent):
        if self.observation_callback is None:
            return np.zeros(0)
        return self.observation_callback(agent, self.world)

    # get dones for a particular agent
    # unused right now -- agents are allowed to go beyond the viewing screen
    def _get_done(self, agent):
        if self.done_callback is None:
            if self.current_step >= self.world_length:
                return True
            else:
                if all(i.state.life == 0 for i in self.world.landmarks):
                    return True
                if all(j.state.life == 0 for j in self.world.agents):
                    return True
                return False
        return self.done_callback(agent, self.world)

    # get reward for a particular agent
    def _get_reward(self, agent):
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)

    # set env action for a particular agent
    def _set_action(self, action, agent, action_space, time=None):
        agent.action.u = np.zeros(self.world.dim_p)
        agent.action.c = np.zeros(self.world.dim_c)
        # process action
        if isinstance(action_space, MultiDiscrete):  # 不运行
            act = []
            size = action_space.high - action_space.low + 1
            index = 0
            for s in size:
                act.append(action[index:(index + s)])
                index += s
            action = act

        else:  # 运行，action被多套了一个中括号，所以下面才需要多加个[0]
            action = [action]
        if agent.movable:
            # physical action
            if self.discrete_action_input:  # 只会运行else
                agent.action.u = np.zeros(self.world.dim_p)
                # process discrete action
                if action[0] == 1:
                    agent.action.u[0] = -1.0
                if action[0] == 2:
                    agent.action.u[0] = +1.0
                if action[0] == 3:
                    agent.action.u[1] = -1.0
                if action[0] == 4:
                    agent.action.u[1] = +1.0
                d = self.world.dim_p
            else:
                if self.discrete_action_space:  # 只运行这里的

                    # 27维情况
                    d = 27
                    # 先把各种情形取值的序号提取出来
                    situation = [0, 1, -1]
                    rand = 0
                    zong = []  # 全部枚举
                    for x in situation:
                        for y in situation:
                            for z in situation:
                                zong.append([rand, x, y, z])
                                rand += 1
                    cunchu0 = [[], [], []]  # 里面三个是xyz
                    cunchu_1 = [[], [], []]
                    cunchu1 = [[], [], []]
                    xu = [1, 2, 3]
                    for i in zong:
                        for j in xu:
                            if i[j] == 0:
                                cunchu0[j - 1].append(i[0])  # 是0的序号，其实没遍历根本不用管
                            if i[j] == -1:
                                cunchu_1[j - 1].append(i[0])  # 是-1的序号
                            if i[j] == 1:
                                cunchu1[j - 1].append(i[0])  # 是1的序号
                    # 第一个变量，赋值给agent.action.u[0]
                    a = [0, 0, 0]  # 三个位置分别是0，-1，1
                    # 思路是遍历1和-1有没有1的地方，通过不断相加方式（0又不影响，有1就加上了）
                    for a1 in cunchu_1[0]:  # 遍历所有有没有-1的地方
                        a[1] = a[1] + action[0][a1]  # 有1就加上
                    for a2 in cunchu1[0]:  # 遍历所有有没有1的地方
                        a[2] = a[2] + action[0][a2]  # 有1就加上
                    agent.action.u[0] = a[1] * -1 + a[2]  # 最后加权
                    # 第二个变量，赋值给agent.action.u[1]
                    b = [0, 0, 0]  # 三个位置分别是0，-1，1
                    # 思路是遍历1和-1有没有1的地方，通过不断相加方式（0又不影响，有1就加上了）
                    for b1 in cunchu_1[1]:  # 遍历所有有没有-1的地方
                        b[1] = b[1] + action[0][b1]  # 有1就加上
                    for b2 in cunchu1[1]:  # 遍历所有有没有1的地方
                        b[2] = b[2] + action[0][b2]  # 有1就加上
                    agent.action.u[1] = b[1] * -1 + b[2]  # 最后加权
                    # 第三个变量，赋值给agent.action.u[2]
                    c = [0, 0, 0]  # 三个位置分别是0，-1，1
                    # 思路是遍历1和-1有没有1的地方，通过不断相加方式（0又不影响，有1就加上了）
                    for c1 in cunchu_1[2]:  # 遍历所有有没有-1的地方
                        c[1] = c[1] + action[0][c1]  # 有1就加上
                    for c2 in cunchu1[2]:  # 遍历所有有没有1的地方
                        c[2] = c[2] + action[0][c2]  # 有1就加上
                    agent.action.u[2] = c[1] * -1 + c[2]  # 最后加权
                else:  # 不运行
                    if self.force_discrete_action:
                        p = np.argmax(action[0][0:self.world.dim_p])
                        action[0][:] = 0.0
                        action[0][p] = 1.0
                    agent.action.u = action[0][0:self.world.dim_p]
                    d = self.world.dim_p

            # 线加速度/角加速度theta phi，这里是上限
            sensitivity_v = 0.006 * 4
            sensitivity_w = math.pi / 24
            # '''三维新增'''
            sensitivity_m = math.pi / 24
            if agent.accel is not None:
                sensitivity = agent.accel
            # 反馈去控制对应的量，这里是三个加速度
            agent.action.u[0] *= sensitivity_v
            agent.action.u[1] *= sensitivity_w
            agent.action.u[2] *= sensitivity_m

            if (not agent.silent) and (not isinstance(action_space, MultiDiscrete)):
                action[0] = action[0][d:]
            else:
                action = action[1:]

        if not agent.silent:
            # communication action
            if self.discrete_action_input:
                agent.action.c = np.zeros(self.world.dim_c)
                agent.action.c[action[0]] = 1.0
            else:
                agent.action.c = action[0]

            action = action[1:]

        # make sure we used all elements of action
        assert len(action) == 0

    # reset rendering assets
    def _reset_render(self):
        self.render_geoms = None
        self.render_geoms_xform = None

    # create receptor field locations in local coordinate frame
    def _make_receptor_locations(self, agent):
        receptor_type = 'polar'
        range_min = 0.05 * 2.0
        range_max = 1.00
        dx = []
        # circular receptive field
        if receptor_type == 'polar':
            for angle in np.linspace(-np.pi, +np.pi, 8, endpoint=False):
                for distance in np.linspace(range_min, range_max, 3):
                    dx.append(
                        distance * np.array([np.cos(angle), np.sin(angle)]))
            # add origin
            dx.append(np.array([0.0, 0.0]))
        # grid receptive field
        if receptor_type == 'grid':
            for x in np.linspace(-range_max, +range_max, 5):
                for y in np.linspace(-range_max, +range_max, 5):
                    dx.append(np.array([x, y]))
        return dx