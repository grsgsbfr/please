import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import os


def find_event_file(base_dir):
    """递归查找第一个TensorBoard事件文件"""
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if 'tfevents' in file:
                return os.path.join(root, file)
    return None


def plot_reward_curve(log_dir, tag, output_filename='reward_curve.png'):
    print(f"正在以下目录中搜索日志：{log_dir}")
    event_path = find_event_file(log_dir)

    if not event_path:
        print("错误：未找到任何事件文件，请检查路径是否正确。")
        return

    print(f"找到日志文件：{event_path}")

    # 加载日志数据
    try:
        ea = event_accumulator.EventAccumulator(event_path, size_guidance={event_accumulator.SCALARS: 0})
        ea.Reload()
    except Exception as e:
        print(f"无法读取日志文件：{e}")
        return

    # 检查目标标签是否存在
    available_tags = ea.Tags()['scalars']
    if tag not in available_tags:
        print(f"警告：未找到标签 '{tag}'。")
        print(f"可用标签列表：{available_tags}")
        # 若精确匹配失败，自动查找包含"reward"的标签
        matching = [t for t in available_tags if 'reward' in t]
        if matching:
            print(f"是否你想使用：'{matching[0]}'？将自动采用该标签。")
            tag = matching[0]
        else:
            return

    # 提取数据并绘制曲线
    scalar_events = ea.Scalars(tag)
    steps = [e.step for e in scalar_events]
    values = [e.value for e in scalar_events]

    plt.figure(figsize=(10, 6))
    plt.plot(steps, values, linewidth=1.5, label='Reward')
    plt.xlabel('训练步数')
    plt.ylabel('奖励值')
    plt.title(f'训练曲线：{tag}')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    plt.savefig(output_filename)
    print(f"奖励曲线已保存至 {output_filename}")
    plt.show()


if __name__ == '__main__':
    # 1. 将该路径指向你的实验运行主目录（例如 'run1' 或 'run32' 下的logs文件夹）
    # 请勿添加 '/average_episode_rewards/' 这类深层子文件夹路径
    log_directory = r'D:\2025.6.16(8)\MAPPO_MPE_3_simple\on-policy-main\onpolicy\scripts\results\MPE\simple_spread\rmappo\check\run32\logs'

    # 2. 目标标签名称（通常是 'average_episode_rewards' 或 'average_episode_rewards/average_episode_rewards'）
    target_tag = 'average_episode_rewards'

    plot_reward_curve(log_directory, target_tag)