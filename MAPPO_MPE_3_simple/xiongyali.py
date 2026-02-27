
from scipy.optimize import linear_sum_assignment
# 通用性的匈牙利算法目标匹配
def hungarian_allocation_general(cost_martix_hug):
    cost_martix_hug_split = cost_martix_hug
    group_assign_table = np.zeros((cost_martix_hug.shape[0], cost_martix_hug.shape[1]))
    vertical_seq = [0+i for i in range(cost_martix_hug.shape[0])]
    lateral_seq = [0+i for i in range(cost_martix_hug.shape[1])]
    
    # 若为空矩阵直接返回
    if cost_martix_hug.shape[0] == 0 or cost_martix_hug.shape[1] == 0:
        return group_assign_table
    
    end_flag_1 = len(vertical_seq) > len(lateral_seq)
    end_flag_2 = len(vertical_seq) > len(lateral_seq)
    end_flag_last = False
    # 用一个[(,),(,)]记录分配到虚拟对手的坐标
    virtual_pos = []
    for i in range(20): # 这里的10是随便定的，可以根据实际情况调整,指的是最多进行多少次分配
        
        # 通过用最大优势值减去每个元素来实现
        max_advantage = np.max(cost_martix_hug_split)
        cost_matrix = max_advantage - np.array(cost_martix_hug_split)
        
        # 改进匈牙利算法
        num_us_units = cost_matrix.shape[0]
        num_enemy_units = cost_matrix.shape[1]

        # 找出行列中的最大值    
        max_dim = max(num_us_units, num_enemy_units)
        
        # 创建一个填充后的方阵
        # 填充值为一个非常小的数，表示这些单元不会被选中
        filled_matrix = np.full((max_dim, max_dim), fill_value=10000.0)
        filled_matrix[:num_us_units, :num_enemy_units] = cost_matrix
        
        # 使用匈牙利算法进行分配
        # 记录分配结果
        row_ind, col_ind = linear_sum_assignment(filled_matrix)
        
        vertical_seq_copy = vertical_seq.copy()
        lateral_seq_copy = lateral_seq.copy()
        
        for us_i,enemy_i in zip(row_ind, col_ind):
            if filled_matrix[us_i][enemy_i] == 10000.0:
                virtual_pos.append((us_i,enemy_i))
            else:
                group_assign_table[vertical_seq[us_i]][lateral_seq[enemy_i]] = 1
                vertical_seq_copy.remove(vertical_seq[us_i])
                lateral_seq_copy.remove(lateral_seq[enemy_i])
                
        vertical_seq = vertical_seq_copy
        lateral_seq = lateral_seq_copy
        
        
        # 利用group_assign_table更新cost_martix_hug_split，并自我更新
        if len(vertical_seq) == 0 and len(lateral_seq) > 0: # 我方不剩余,敌方剩余
            vertical_seq = [0+i for i in range(cost_martix_hug.shape[0])]
            cost_martix_hug_split = cost_martix_hug[:,lateral_seq]
        elif len(lateral_seq) == 0 and len(vertical_seq) > 0: # 敌方不剩余，我方剩余
            lateral_seq = [0+i for i in range(cost_martix_hug.shape[1])]
            cost_martix_hug_split = cost_martix_hug[vertical_seq,:]
        elif len(vertical_seq) == 0 and len(lateral_seq) == 0: # 双方均无剩余
            break
        else: # 双方均有剩余
            print("error: 双方均有剩余")
            break
        # 大小交替或相等时，停止分配（还需要再分配一次）
        if end_flag_last:
            break
        
        end_flag_2 = len(vertical_seq) > len(lateral_seq)
        if end_flag_1 == end_flag_2:
            continue
        else:
            end_flag_last = True
            continue
        
    return group_assign_table