import pandas as pd
import matplotlib.pyplot as plt

# 1. 加载数据
file_path = '2026.2.5_reward.csv'

# 跳过损坏的行，避免读取失败
try:
    df = pd.read_csv(file_path, on_bad_lines='skip')
except:
    df = pd.read_csv(file_path, error_bad_lines=False)

# 2. 数据清理
# 转换为数值类型，转换失败的值设为NaN，随后删除含NaN的行
df['Step'] = pd.to_numeric(df['Step'], errors='coerce')
df['Reward'] = pd.to_numeric(df['Reward'], errors='coerce')
df.dropna(inplace=True)

# 按步数排序（修复“曲线回连”问题的核心步骤）
df = df.sort_values(by='Step')

# 移除重复步数（若训练重启，保留最新一轮训练的数据）
df = df.drop_duplicates(subset='Step', keep='last')

# 3. 曲线平滑
# 应用滚动平均，透过震荡看真实的训练趋势
df['Smoothed_Reward'] = df['Reward'].rolling(window=50).mean()

# 4. 绘制曲线
plt.figure(figsize=(12, 6))
# 灰色浅线绘制原始奖励曲线
plt.plot(df['Step'], df['Reward'], alpha=0.3, color='gray', label='原始奖励')
# 蓝色粗线绘制平滑后的奖励趋势曲线
plt.plot(df['Step'], df['Smoothed_Reward'], color='blue', linewidth=2, label='平滑后趋势')

plt.xlabel('训练步数')
plt.ylabel('平均回合奖励')
plt.title('训练奖励曲线（已清理 & 平滑）')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

output_file = 'cleaned_reward_curve.png'
plt.savefig(output_file)
print(f"已清理的奖励曲线已保存至 {output_file}")