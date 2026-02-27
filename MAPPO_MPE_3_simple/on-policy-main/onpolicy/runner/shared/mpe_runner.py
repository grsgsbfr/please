import time
import csv
import numpy as np
import torch
import copy
import shutil
from collections import deque
from onpolicy.runner.shared.base_runner import Runner
from pathlib import Path


def _t2n(x):
    return x.detach().cpu().numpy()


class MPERunner(Runner):
    """
    Runner for MPE training with JSBSim 6-DOF support.
    FIX: Corrected data recording to prevent 'Auto-Reset' artifacts in visualization.
    """

    def __init__(self, config):
        super(MPERunner, self).__init__(config)

        # --- Visualization Data Storage ---
        self.all_episodes_data = {}  # Not strictly used if we save per-episode
        self.current_episode_data = {}  # Buffer for the current specific episode

        # --- Curriculum & Win Rate Logic ---
        self.win_history = deque(maxlen=100)
        self.curriculum_activated = False
        self.target_win_rate = 0.90
        self.min_warmup_steps = 500000
        self.max_timeout_steps = 2000000

        # --- Top 5 Storage ---
        self.top_episodes = {
            'stationary': [],
            'moving': []
        }
        self.max_top_k = 5

        # --- Reward Logging Storage ---
        self.episode_reward_history = []

    def run(self):
        # We generally do NOT use self.warmup() in the episodic loop structure
        # to ensure we have total control over the reset timing.

        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        cumulative_total_steps = 0

        print(f"Starting Training with Fixed Data Recording. Total Episodes: {episodes}")

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            # 1. EXPLICIT RESET at the start of the episode
            # This ensures 'obs' corresponds to Step 0 (Time 0.0)
            obs = self.envs.reset()

            # Re-initialize the RNN states for the new episode
            if self.use_centralized_V:
                share_obs = obs.reshape(self.n_rollout_threads, -1)
                share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
            else:
                share_obs = obs

            self.buffer.share_obs[0] = share_obs.copy()
            self.buffer.obs[0] = obs.copy()
            self.buffer.rnn_states[0] = np.zeros_like(self.buffer.rnn_states[0])
            self.buffer.rnn_states_critic[0] = np.zeros_like(self.buffer.rnn_states_critic[0])
            self.buffer.masks[0] = np.ones_like(self.buffer.masks[0])

            # 2. CLEAR DATA BUFFER
            # Crucial: Must be done exactly here to prevent "mixing" previous episode data
            self._init_episode_storage()

            # 3. RECORD INITIAL STATE (S_0)
            # We record BEFORE any step is taken to capture the starting positions.
            # We use Thread 0 (envs[0]) for visualization.
            self._record_step_data(self.envs.envs[0])

            accumulated_episode_reward = 0.0
            step = 0
            episode_ended = False

            while step < self.episode_length:
                # A. Collect Action
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)

                # B. Step Environment
                obs, rewards, dones, infos = self.envs.step(actions_env)

                # C. Accumulate Reward (Thread 0)
                accumulated_episode_reward += rewards[0][0][0]

                # D. Store into Buffer (for Training)
                data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic
                self.insert(data)

                # E. CHECK FOR AUTO-RESET (The Fix)
                # If Thread 0 is "done", the environment has ALREADY reset to random positions for the NEXT episode.
                # We must NOT record this data point, or we will see a "teleport" glitch.
                if np.all(dones[0]):
                    episode_ended = True
                    # Do NOT record _record_step_data here.
                    # We break immediately to finalize this episode.
                    step += 1  # Count this step
                    break
                else:
                    # Episode is continuing. The state in 'envs[0]' is the valid result of the action.
                    # Record S_{t+1}
                    self._record_step_data(self.envs.envs[0])

                step += 1

            # Update Global Steps
            cumulative_total_steps += step * self.n_rollout_threads

            # --- Post-Episode Logic (Curriculum & Saving) ---

            # Win Check
            is_win = self._check_win(self.envs.envs[0])
            self.win_history.append(1 if is_win else 0)
            current_win_rate = sum(self.win_history) / len(self.win_history) if self.win_history else 0.0

            # Curriculum Check
            if not self.curriculum_activated:
                mastery_met = (current_win_rate >= self.target_win_rate) and (
                            cumulative_total_steps >= self.min_warmup_steps)
                timeout_met = (cumulative_total_steps >= self.max_timeout_steps)

                if mastery_met or timeout_met:
                    trigger_reason = "Mastery" if mastery_met else "Timeout"
                    print(f"\n[Curriculum] Trigger: {trigger_reason}! Enabling Enemy Movement.")
                    if hasattr(self.envs, 'enable_enemy_movement'):
                        self.envs.enable_enemy_movement()
                    self.curriculum_activated = True

            current_phase = "moving" if self.curriculum_activated else "stationary"

            # Save if it's a Top 5 Episode
            self._update_top_episodes(current_phase, accumulated_episode_reward, step)

            # Save reward statistics for later csv export
            self.episode_reward_history.append({
                "episode": episode,
                "total_steps": cumulative_total_steps,
                "episode_steps": step,
                "phase": current_phase,
                "is_win": int(is_win),
                "win_rate": float(current_win_rate),
                "episode_reward": float(accumulated_episode_reward),
            })

            # Training Update
            self.compute()
            train_infos = self.train()
            # 2. [新增] 计算并记录奖励值，适配export_rewards.py脚本
            # ----------------------------------------------------------------
            # 计算当前批次（经验缓冲区）的平均步奖励，
            # 乘以单回合步数，估算出单回合的总奖励值
            avg_step_reward = np.mean(self.buffer.rewards)
            avg_episode_reward = avg_step_reward * self.episode_length

            # 关键注意：该键名必须与你的导出脚本中的标签名完全一致
            train_infos["average_episode_rewards"] = avg_episode_reward
            # ----------------------------------------------------------------

            # 3. 写入TensorBoard日志（并打印到控制台）
            if episode % self.log_interval == 0:
                print(
                    f"第{episode}/{episodes}回合 | 累计步数 {cumulative_total_steps} | 本回合奖励 {accumulated_episode_reward:.2f} | 胜率: {current_win_rate:.2f}")

                # 该函数会将train_infos字典中的所有数据写入TensorBoard日志文件
                self.log_train(train_infos, cumulative_total_steps)

            # 按间隔保存模型，或训练最后一回合时保存
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            # Logging
            if episode % self.log_interval == 0:
                print(
                    f"Ep {episode}/{episodes} | Steps {cumulative_total_steps} | Rew {accumulated_episode_reward:.2f} | Phase: {current_phase} | WinRate: {current_win_rate:.2f}")
                avg_step_reward = np.mean(self.buffer.rewards)
                train_infos["average_episode_rewards"] = avg_step_reward * self.episode_length
                self.log_train(train_infos, cumulative_total_steps)

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

        # End of Training: Write Top Trajectories to Disk
        self._save_top_trajectories()
        self._save_reward_history()

    def _init_episode_storage(self):
        """Initializes the dictionary to store episode data."""
        self.current_episode_data = {
            'phi': {f'agent_phi_{i + 1}': [] for i in range(self.all_args.num_agents)},
            'place': {f'agent_place_{i + 1}': [] for i in range(self.all_args.num_agents)},
            'theta': {f'agent_theta_{i + 1}': [] for i in range(self.all_args.num_agents)},
            'landmark_phi': {f'landmark_phi_{i + 1}': [] for i in range(self.all_args.num_landmarks)},
            'landmark_place': {f'landmark_place_{i + 1}': [] for i in range(self.all_args.num_landmarks)},
            'landmark_theta': {f'landmark_theta_{i + 1}': [] for i in range(self.all_args.num_landmarks)}
        }

    def _record_step_data(self, env_instance):
        """
        Helper to extract state from the environment wrapper and append to storage.
        """
        # Record Agents
        for i in range(self.all_args.num_agents):
            agent = env_instance.world.agents[i]
            # Essential: Use .copy() for numpy arrays to avoid reference issues
            self.current_episode_data['place'][f'agent_place_{i + 1}'].append(agent.state.p_pos.copy())
            self.current_episode_data['phi'][f'agent_phi_{i + 1}'].append(agent.state.phi)
            self.current_episode_data['theta'][f'agent_theta_{i + 1}'].append(agent.state.theta)

        # Record Landmarks
        for i in range(self.all_args.num_landmarks):
            landmark = env_instance.world.landmarks[i]
            self.current_episode_data['landmark_place'][f'landmark_place_{i + 1}'].append(landmark.state.p_pos.copy())
            self.current_episode_data['landmark_phi'][f'landmark_phi_{i + 1}'].append(landmark.state.phi)
            self.current_episode_data['landmark_theta'][f'landmark_theta_{i + 1}'].append(landmark.state.theta)

    def _check_win(self, env_instance):
        try:
            # Win if all enemies (landmarks) are destroyed/dead
            return all(lm.state.life <= 0 for lm in env_instance.world.landmarks)
        except:
            return False

    def _update_top_episodes(self, phase, reward, steps):
        top_list = self.top_episodes[phase]
        episode_pack = {
            'reward': reward,
            'steps': steps,
            'data': copy.deepcopy(self.current_episode_data)
        }

        # Logic: Maintain Top K sorted by Reward
        if len(top_list) < self.max_top_k:
            top_list.append(episode_pack)
            top_list.sort(key=lambda x: x['reward'], reverse=True)
        else:
            if reward > top_list[-1]['reward']:
                top_list[-1] = episode_pack
                top_list.sort(key=lambda x: x['reward'], reverse=True)

    def _save_top_trajectories(self):
        base_dir = Path(self.run_dir) / "best_trajectories"
        if base_dir.exists(): shutil.rmtree(base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        print("\n[Saving] Writing Top 5 Adversarial Episodes data to disk...")

        for phase in ['stationary', 'moving']:
            phase_dir = base_dir / phase
            phase_dir.mkdir(exist_ok=True)

            for rank, ep_data in enumerate(self.top_episodes[phase]):
                folder_name = f"rank{rank + 1}_rew{ep_data['reward']:.2f}_steps{ep_data['steps']}"
                save_path = phase_dir / folder_name
                save_path.mkdir(exist_ok=True)

                raw_data = ep_data['data']
                # Save as .npy files
                for key_type in ['place', 'phi', 'theta']:  # Agents
                    for k, v in raw_data[key_type].items():
                        # agent_place_1 -> 1
                        idx = k.split('_')[-1]
                        name = f"agent_{key_type}_{idx}.npy"
                        np.save(str(save_path / name), np.array(v))

                for key_type in ['landmark_place', 'landmark_phi', 'landmark_theta']:  # Landmarks
                    for k, v in raw_data[key_type].items():
                        idx = k.split('_')[-1]
                        name = f"landmark_{key_type.split('_')[1]}_{idx}.npy"
                        np.save(str(save_path / name), np.array(v))

    def _save_reward_history(self):
        reward_dir = Path(self.run_dir) / "reward_logs"
        reward_dir.mkdir(parents=True, exist_ok=True)

        csv_path = reward_dir / "episode_rewards.csv"
        fieldnames = [
            "episode",
            "total_steps",
            "episode_steps",
            "phase",
            "is_win",
            "win_rate",
            "episode_reward",
        ]

        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.episode_reward_history)

        np.save(str(reward_dir / "episode_rewards.npy"),
                np.array([item["episode_reward"] for item in self.episode_reward_history], dtype=np.float32))
        print(f"[Saving] Episode rewards exported to: {csv_path}")

    # Standard MAPPO helper methods below...
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_states, rnn_states_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                                              np.concatenate(self.buffer.obs[step]),
                                              np.concatenate(self.buffer.rnn_states[step]),
                                              np.concatenate(self.buffer.rnn_states_critic[step]),
                                              np.concatenate(self.buffer.masks[step]))
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))
        # Handle Action Space type (Discrete vs Continuous)
        if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
            for i in range(self.envs.action_space[0].shape):
                uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                if i == 0:
                    actions_env = uc_actions_env
                else:
                    actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
        elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
            actions_env = np.squeeze(np.eye(self.envs.action_space[0].n)[actions], 2)
        else:
            # Continuous / Box (For JSBSim)
            actions_env = actions

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data
        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size),
                                             dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]),
                                                    dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs
        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic, actions, action_log_probs, values, rewards,
                           masks)
