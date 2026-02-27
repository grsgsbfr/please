# import pandas as pd
# import os
# from tensorboard.backend.event_processing import event_accumulator
#
#
# def export_clean_csv(log_dir, tag, output_csv='clean_rewards.csv'):
#     # 1. 查找TensorBoard事件文件
#     event_files = [f for f in os.listdir(log_dir) if 'tfevents' in f]
#     if not event_files:
#         print(f"错误：在目录 {log_dir} 中未找到事件文件")
#         return
#     event_path = os.path.join(log_dir, event_files[0])
#     print(f"正在读取日志文件：{event_files[0]}...")
#
#     # 2. 加载数据（包含系统时间，用于按时间顺序排序）
#     ea = event_accumulator.EventAccumulator(event_path, size_guidance={event_accumulator.SCALARS: 0})
#     ea.Reload()
#
#     if tag not in ea.Tags()['scalars']:
#         print(f"错误：未找到标签 '{tag}'，可用标签：{ea.Tags()['scalars']}")
#         return
#
#     # 提取步数、奖励值和时间戳
#     scalar_events = ea.Scalars(tag)
#     data = []
#     for e in scalar_events:
#         data.append({
#             'WallTime': e.wall_time,  # 记录数据生成的真实系统时间
#             'Step': e.step,
#             'Reward': e.value
#         })
#
#     # 3. 创建数据框并按系统时间排序（确保按时间先后顺序处理数据）
#     df = pd.DataFrame(data)
#     df = df.sort_values(by='WallTime')
#
#     # 4. 检测训练重启点（核心：修复混杂数据的关键步骤）
#     # 查找步数出现下降的位置（例如：10000000步 → 0步，即为重启点）
#     # 最后一次出现步数下降的位置，就是最新一轮有效训练的起始点
#     last_reset_index = 0
#     steps = df['Step'].values
#     for i in range(1, len(steps)):
#         if steps[i] < steps[i - 1]:
#             last_reset_index = i
#             print(f"检测到训练重启，位置在索引 {i}（步数从 {steps[i - 1]} 降至 {steps[i]}）。将丢弃此前的旧数据。")
#
#     # 仅保留最新一轮训练的数据
#     df_clean = df.iloc[last_reset_index:].copy()
#
#     # 5. 移除重复数据（若同一轮训练中存在步数重复的日志，保留最新记录）
#     df_clean = df_clean.drop_duplicates(subset='Step', keep='last')
#
#     # 6. 按步数排序，生成最终的平滑数据
#     df_clean = df_clean.sort_values(by='Step')
#
#     # 7. 保存清理后的CSV文件
#     df_clean[['Step', 'Reward']].to_csv(output_csv, index=False)
#     print(f"\n处理成功！清理后的数据已保存至：{os.path.abspath(output_csv)}")
#     print(f"原始数据点数量：{len(df)}")
#     print(f"清理后数据点数量：{len(df_clean)}")
#
#
# if __name__ == '__main__':
#     # 请将该路径修改为你的日志文件夹路径
#     log_directory = r'D:\2025.6.16.2\MAPPO_MPE_3_simple\on-policy-main\onpolicy\scripts\results\MPE\simple_spread\rmappo\check\run2\logs'
#
#     target_tag = 'average_episode_rewards'  # 目标奖励标签
#
#     export_clean_csv(log_directory, target_tag)

#————————————————————————————————下面的代码是得到数据的csv格式，但是存在保留旧格式数据的问题————————————————————————————————————————2025.12.23已解决

import pandas as pd
import os
from tensorboard.backend.event_processing import event_accumulator


def export_reward_values(log_dir, tag, output_csv='reward_values.csv'):
    # 1. 查找事件文件（与你的plot_rewards.py逻辑一致）
    event_files = [f for f in os.listdir(log_dir) if 'tfevents' in f]
    if not event_files:
        print(f"在目录 {log_dir} 中未找到事件文件")
        return
    event_path = os.path.join(log_dir, event_files[0])

    # 2. 加载日志数据
    ea = event_accumulator.EventAccumulator(event_path, size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()

    # 检查目标标签是否存在
    if tag not in ea.Tags()['scalars']:
        print(f"未找到标签 '{tag}'，可用标签：{ea.Tags()['scalars']}")
        return

    # 3. 提取奖励具体数值
    scalar_events = ea.Scalars(tag)
    steps = [e.step for e in scalar_events]
    values = [e.value for e in scalar_events]

    # 4. 保存到CSV文件
    df = pd.DataFrame({'Step': steps, 'Reward': values})
    df.to_csv(output_csv, index=False)
    print(f"奖励具体数值已保存至：{os.path.abspath(output_csv)}")

    # 可选功能：在控制台打印最后5个奖励值（快速查看训练最终结果）
    print("\n最后5个奖励值：")
    print(df.tail(5))


if __name__ == '__main__':
    # 填写你的日志目录路径
    log_directory = r'D:\2025.6.16.3\MAPPO_MPE_3_simple\on-policy-main\onpolicy\scripts\results\MPE\simple_spread\rmappo\check\run12\logs'
    # 导出奖励值
    export_reward_values(log_directory, 'average_episode_rewards')