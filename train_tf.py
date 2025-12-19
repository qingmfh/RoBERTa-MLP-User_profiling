import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from datetime import datetime

# 尝试导入 XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("未检测到 xgboost 库，将跳过 XGBoost 模型。")

# 1. 读取数据
print("正在读取数据...")
df = pd.read_csv('data.csv')
df = df[df['gender'].isin(['male', 'female', 'brand'])]
df['combined_text'] = df['combined_text'].fillna('')

# 2. 文本特征（TF-IDF）
print("提取文本特征 (TF-IDF)...")
# 增加 max_features 以获取更多信息，Baseline 也要强一点
tfidf = TfidfVectorizer(max_features=1000) 
X_text = tfidf.fit_transform(df['combined_text'])

# 3. 结构化特征
print("提取结构化特征...")
def hex_to_rgb_norm(hex_str):
    try:
        hex_str = str(hex_str).strip().lstrip('#')
        if len(hex_str) != 6: return [0.0, 0.0, 0.0]
        r, g, b = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
        return [r/255.0, g/255.0, b/255.0]
    except: return [0.0, 0.0, 0.0]

def parse_account_age(created_str):
    try:
        created_dt = datetime.strptime(str(created_str), "%m/%d/%y %H:%M")
        ref_date = datetime(2016, 1, 1)
        return max(0, (ref_date - created_dt).days)
    except: return 0

struct_feats = []
# Log 变换
struct_feats.append(np.log1p(df['tweet_count'].fillna(0).values).reshape(-1,1))
struct_feats.append(np.log1p(df['fav_number'].fillna(0).values).reshape(-1,1))
# 颜色
struct_feats.append(df[['link_color_r','link_color_g','link_color_b']].fillna(0).values)
sidebar_rgb = np.array(df['sidebar_color'].fillna('000000').apply(hex_to_rgb_norm).tolist())
struct_feats.append(sidebar_rgb)
# 年龄
ages = df['created'].apply(parse_account_age).values.reshape(-1,1)
struct_feats.append(ages)
# 时区
tz_enc = LabelEncoder().fit_transform(df['user_timezone'].fillna('Unknown').astype(str)).reshape(-1,1)
struct_feats.append(tz_enc)

X_struct = np.hstack(struct_feats)
# 使用 MinMaxScaler 确保非负，以便用于 MultinomialNB
# 同时也对 SVM 和 LR 友好
X_struct = MinMaxScaler().fit_transform(X_struct)

# 4. 拼接特征
X = hstack([X_text, X_struct])

# 5. 标签
le = LabelEncoder()
y = le.fit_transform(df['gender'])
target_names = le.classes_

# 6. 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 7. 定义模型
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC(kernel='linear', probability=True), # 线性核通常对文本分类效果好且快
}

if HAS_XGB:
    models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

# 8. 训练与评估
results = {}
print("\n开始训练模型...")

for name, model in models.items():
    print(f"正在训练 {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")
    # 打印详细报告
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("-" * 30)

# 9. 绘制对比图
print("\n绘制准确率对比图...")
plt.figure(figsize=(10, 6))
# 使用折线图绘制，更清晰地展示模型间的性能差异
model_names = list(results.keys())
accuracies = list(results.values())

# 使用深蓝色 (#0077b6) 和方形标记 ('s')，保持颜色一致
plt.plot(model_names, accuracies, marker='s', markersize=10, linestyle='-', linewidth=3, color='#0077b6', markerfacecolor='#0077b6', markeredgecolor='#0077b6')
plt.title('TF-IDF', fontsize=14, pad=20)
plt.ylabel('Accuracy', fontsize=12)
plt.xlabel('Models', fontsize=12)

# 动态缩放 y 轴，让折线的起伏更明显，方便论文观察差距
plt.ylim(min(accuracies) - 0.02, max(accuracies) + 0.03) 
plt.grid(True, linestyle=':', alpha=0.6)

# 在折线点上显示数值
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.005, f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('model_comparison_tfidf.png')
print("图表已保存为 model_comparison_tfidf.png")

# 10. 生成用户画像 (使用 SVD 降维作为 Baseline 的画像)
print("\n生成 Baseline 用户画像 (SVD)...")
svd = TruncatedSVD(n_components=128, random_state=42)
user_profiles = svd.fit_transform(X)
np.save('user_profiles_tfidf.npy', user_profiles)
print('用户画像已保存, shape:', user_profiles.shape)

# 保存带画像的数据
# 注意：这里只保存前 128 维 SVD 特征作为向量，方便后续对比
df['user_vector_tfidf'] = list(user_profiles)
# df.to_csv('data_with_profiles_tfidf.csv', index=False) # 文件较大，按需保存
print("Baseline 流程结束。")