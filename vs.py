import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负
# 读取数据
df = pd.read_csv('data.csv')

# 遍历每一列，统计分布并可视化
for col in df.columns:
    print(f"\n字段: {col}")
    unique_count = df[col].nunique(dropna=False)
    print(f"种类数: {unique_count}")
    value_counts = df[col].value_counts(dropna=False)
    percent = value_counts / len(df) * 100
    summary = pd.DataFrame({'数量': value_counts, '占比(%)': percent.round(2)})
    print(summary)
    if unique_count > 10:
        print(f"{col} 字段种类数大于10，仅输出统计信息，不绘图。\n")
        continue
    # 可视化饼状图
    plt.figure(figsize=(6, 6))
    plt.pie(summary['占比(%)'], labels=summary.index.astype(str), autopct='%1.1f%%', startangle=140, textprops={'fontsize': 10})
    plt.title(f"{col} 各类别占比")
    plt.axis('equal')
    plt.tight_layout()
    plt.show()