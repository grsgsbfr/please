import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import os


def find_event_file_with_tag(base_dir, target_tag):
    """
    递归搜索包含指定标签的TensorBoard事件文件
    """
    if not os.path.exists(base_dir):
        print(f"错误：目录 {base_dir} 不存在。")
        return None, None

    # 1. 查找所有tfevents文件
    event_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if 'tfevents' in file:
                event_files.append(os.path.join(root, file))

    if not event_files:
        print(f"在 {base_dir} 及其子目录中未找到任何'tfevents'文件。")
        return None, None

    # 2. 检查每个文件是否包含目标标签
    print(f"找到 {len(event_files)} 个事件文件。正在扫描标签 '{target_tag}'...")

    available_tags = set()

    for file_path in event_files:
        try:
            ea = event_accumulator.EventAccumulator(file_path,
                                                    size_guidance={event_accumulator.SCALARS: 0})
            ea.Reload()
            tags = ea.Tags()['scalars']
            available_tags.update(tags)

            if target_tag in tags:
                print(f"在以下文件中找到目标标签：{file_path}")
                return file_path, ea
        except Exception as e:
            print(f"无法读取文件 {file_path}：{e}")
            continue

    print(f"\n错误：未在任何事件文件中找到标签 '{target_tag}'。")
    print(f"已发现的可用标签：{list(available_tags)}")
    return None, None


def plot_reward_curve(log_dir, tag, output_filename='reward_curve.png'):
    # 查找目标文件并加载数据
    event_path, ea = find_event_file_with_tag(log_dir, tag)

    if not ea:
        return

    # 提取数据
    scalar_events = ea.Scalars(tag)
    steps = [e.step for e in scalar_events]
    values = [e.value for e in scalar_events]

    # 绘制曲线
    plt.figure(figsize=(12, 7))
    plt.plot(steps, values, label=tag, linewidth=2)
    plt.xlabel('训练步数')
    plt.ylabel('平均回合奖励')
    plt.title(f'训练奖励曲线：{tag}')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()

    # 保存图片
    plt.savefig(output_filename)
    print(f"奖励曲线已保存至：{os.path.abspath(output_filename)}")
    plt.show()


if __name__ == '__main__':
    # 请将路径指向根级'logs'文件夹，而非深层子文件夹
    # 示例：只需指向'run32'或'logs'目录即可
    log_directory = r'D:\2025.6.16.2\MAPPO_MPE_3_simple\on-policy-main\onpolicy\scripts\results\MPE\simple_spread\rmappo\check\run3'

    # 注意：由于base_runner使用了add_scalars，标签可能是嵌套形式。
    # 若脚本打印的可用标签类似'average_episode_rewards/average_episode_rewards'，
    # 请修改该变量以匹配打印结果。
    reward_tag = 'average_episode_rewards'

    plot_reward_curve(log_directory, reward_tag)