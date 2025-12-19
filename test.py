import matplotlib.pyplot as plt
import numpy as np

# 设置全局字体和样式，确保清晰
plt.rcParams.update({
    'font.size': 12,          # 基础字体大小
    'axes.labelsize': 14,     # 坐标轴标签字体
    'axes.titlesize': 16,     # 图表标题字体
    'xtick.labelsize': 12,    # x轴刻度字体
    'ytick.labelsize': 12,    # y轴刻度字体
    'figure.figsize': (8, 5)  # 图表尺寸
})

# 数据定义
models = ['Naive Bayes', 'Logistic Regression', 'SVM', 'XGBoost']
# TF-IDF数据
tfidf_acc = [0.6541, 0.6824, 0.6860, 0.7020]
# Word2Vec数据
word2vec_acc = [0.5190, 0.6414, 0.6381, 0.6559]
# BERT+MLP数据
bert_mlp_acc = [0.7681, 0.7633, 0.7673, 0.7644]


# 绘制图1：TF-IDF
plt.figure(1)
plt.plot(models, tfidf_acc, marker='s', color='#1f77b4', linewidth=2, markersize=8)
# 标注数值
for i, acc in enumerate(tfidf_acc):
    plt.text(i, acc + 0.002, f'{acc:.4f}', ha='center', fontsize=11)
plt.title('TF-IDF')
plt.ylabel('Accuracy')
plt.ylim(0.64, 0.72)  # 调整y轴范围，突出变化
plt.xticks(rotation=15)  # 旋转x轴标签避免重叠
plt.tight_layout()  # 自动调整布局


# 绘制图2：Word2Vec
plt.figure(2)
plt.plot(models, word2vec_acc, marker='s', color='#ff7f0e', linewidth=2, markersize=8)
for i, acc in enumerate(word2vec_acc):
    plt.text(i, acc + 0.002, f'{acc:.4f}', ha='center', fontsize=11)
plt.title('Word2Vec')
plt.ylabel('Accuracy')
plt.ylim(0.5, 0.7)
plt.xticks(rotation=15)
plt.tight_layout()


# 绘制图3：BERT + MLP
plt.figure(3)
plt.plot(models, bert_mlp_acc, marker='s', color='#2ca02c', linewidth=2, markersize=8)
for i, acc in enumerate(bert_mlp_acc):
    plt.text(i, acc + 0.001, f'{acc:.4f}', ha='center', fontsize=11)
plt.title('BERT + MLP')
plt.ylabel('Accuracy')
plt.ylim(0.74, 0.78)
plt.xticks(rotation=15)
plt.tight_layout()


plt.show()