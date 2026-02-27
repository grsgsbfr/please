import pandas as pd
import os

# 定义原始文件路径（使用r前缀避免转义字符问题）
file_path = r"C:\Users\Administrator\Desktop\工作簿1.xlsx"
# 定义新文件保存路径（保存在桌面，命名为“工作簿1_处理后.xlsx”）
new_file_path = r"C:\Users\Administrator\Desktop\工作簿1_处理后.xlsx"

try:
    # 1. 读取Excel文件
    df = pd.read_excel(file_path)

    # 2. 获取第一列数据（df.iloc[:, 0] 表示所有行、第0列，即第一列）
    first_column = df.iloc[:, 0]

    # 3. 将第一列转换为数值类型（非数字会转为NaN），然后减8
    # errors='coerce' 表示将无法转换为数字的内容转为NaN，避免报错
    df.iloc[:, 0] = pd.to_numeric(first_column, errors='coerce') +2

    # 4. 保存处理后的数据到新Excel文件
    df.to_excel(new_file_path, index=False)  # index=False 不保存行索引

    print(f"处理完成！新文件已保存至：{new_file_path}")

except FileNotFoundError:
    print(f"错误：未找到文件 {file_path}，请检查文件路径和文件名是否正确。")
except Exception as e:
    print(f"处理过程中出现错误：{str(e)}")