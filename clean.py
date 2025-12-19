import pandas as pd
import numpy as np
from datetime import datetime

def hex_to_rgb(hex_str):
    """
    将 Hex 颜色代码 (如 '0084B4') 转换为 RGB 元组 (0, 132, 180)。
    如果转换失败，返回默认值 (例如黑色或平均色)。
    """
    try:
        hex_str = str(hex_str).strip()
        # 移除可能存在的 '#'
        if hex_str.startswith('#'):
            hex_str = hex_str[1:]
        
        # 简单的长度检查，标准的 Hex 应该是 6 位
        if len(hex_str) != 6:
            return -1, -1, -1 # 标记为异常值
            
        # 转换为 RGB
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        
        # 归一化到 0-1 之间 (深度学习模型通常喜欢 0-1 的输入)
        return r/255.0, g/255.0, b/255.0
    except:
        return -1, -1, -1 # 转换出错

def perform_feature_engineering(input_file, output_file):
    print(f"正在读取数据: {input_file} ...")
    try:
        df = pd.read_csv(input_file)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    print(f"原始行数: {len(df)}")

    # ==========================================
    # 1. 数据清洗 (Preprocessing)
    # ==========================================
    
    # 保留 _unit_state == 'finalized'
    if '_unit_state' in df.columns:
        df = df[df['_unit_state'] == 'finalized']
    
    # 剔除 gender == 'unknown'
    if 'gender' in df.columns:
        df = df[df['gender'] != 'unknown']
        # 顺便剔除 gender 为空的行
        df = df.dropna(subset=['gender'])

    print(f"清洗后行数: {len(df)}")

    # ==========================================
    # 2. 特征工程 (Feature Engineering)
    # ==========================================

    # --- A. 文本特征: 拼接 description 和 text ---
    print("正在处理文本特征...")
    # 填充 NaN 为空字符串，防止拼接报错
    df['description'] = df['description'].fillna('')
    df['text'] = df['text'].fillna('')
    
    # 拼接，中间加个空格
    df['combined_text'] = df['description'].astype(str) + " " + df['text'].astype(str)

    # --- B. 颜色特征: link_color (Hex) -> RGB ---
    print("正在处理颜色特征...")
    if 'link_color' in df.columns:
        # 应用转换函数
        rgb_values = df['link_color'].apply(hex_to_rgb)
        
        # 将元组拆分为三列
        # zip(*rgb_values) 会把 [(r1,g1,b1), (r2,g2,b2)] 转置为 [(r1,r2), (g1,g2), (b1,b2)]
        df['link_color_r'], df['link_color_g'], df['link_color_b'] = zip(*rgb_values)
        
        # 简单的缺失值处理：如果转换失败(-1)，可以用平均值填充，或者保留为-1让模型学习
        # 这里我们保留数值，但你也可以选择用 mean() 填充
    else:
        print("警告: 未找到 link_color 列")

    # --- C. 时间特征: tweet_created -> Hour of Day ---
    print("正在处理时间特征...")
    if 'tweet_created' in df.columns:
        # 转换为 datetime 对象
        # errors='coerce' 会将无法解析的时间设为 NaT
        df['dt_created'] = pd.to_datetime(df['tweet_created'], errors='coerce')
        
        # 提取小时 (0-23)
        df['hour_of_day'] = df['dt_created'].dt.hour
        
        # 填充时间解析失败的行 (例如填 -1 或 0)
        df['hour_of_day'] = df['hour_of_day'].fillna(-1).astype(int)
        
        # 删除临时的 datetime 列
        df = df.drop(columns=['dt_created'])
    else:
        print("警告: 未找到 tweet_created 列")

    # ==========================================
    # 3. 保存结果
    # ==========================================
    # 选择需要的列进行保存，避免文件过于杂乱
    # 假设我们需要保留 ID 和标签用于训练
    cols_to_keep = [
        'gender', 
        'combined_text', 
        'link_color_r', 'link_color_g', 'link_color_b', 
        'hour_of_day'
    ]
    
    # 如果想保留所有列，注释掉下面这行，直接用 df.to_csv
    # df_final = df[cols_to_keep] 
    
    print(f"正在保存到: {output_file} ...")
    df.to_csv(output_file, index=False)
    print("特征工程完成！")
    print(df[['gender', 'hour_of_day', 'link_color_r']].head())

if __name__ == "__main__":
    # 输入文件应该是上一步清洗过的 cleaned_data.csv
    # 如果你想直接用原始的 twitter.csv 也可以，因为代码里包含了清洗逻辑
    input_csv = 'cleaned_data.csv' 
    output_csv = 'feature_engineered_data.csv'
    
    import os
    if not os.path.exists(input_csv):
        print(f"未找到 {input_csv}，尝试使用 twitter.csv")
        input_csv = 'twitter.csv'

    perform_feature_engineering(input_csv, output_csv)