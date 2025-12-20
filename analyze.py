import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data.csv')

# 1. 性别统计
gender_counts = df['gender'].value_counts()

# 2. 每种gender的sidebar_color统计（取前6多的颜色，柱子用真实颜色）
def safe_color(c):
    c = str(c).strip().lstrip('#')
    c = c.zfill(6)
    return '#' + c

if 'link_color' in df.columns:
    print("\n每种gender的link_color统计（前6）：")
    for gender in gender_counts.index:
        color_counts = df[df['gender'] == gender]['link_color'].value_counts().head(6)
        print(f"\n{gender}：")
        print(color_counts)
        plt.figure(figsize=(7, 4))
        bar_colors = [safe_color(c) for c in color_counts.index]
        bars = plt.bar(range(len(color_counts)), color_counts.values, color=bar_colors, edgecolor='black')
        plt.xticks(range(len(color_counts)), color_counts.index)
        plt.title(f'{gender} Top 6 link Colors')
        plt.xlabel('Link Color')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()
else:
    print("未找到 link_color 字段。")
