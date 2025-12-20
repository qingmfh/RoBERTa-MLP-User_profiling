import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime

# 尝试导入 XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("未检测到 xgboost 库，将跳过 XGBoost 模型。")

# ==========================================
# 1. 数据读取与预处理
# ==========================================
print("正在读取数据...")
df = pd.read_csv('data.csv')
df = df[df['gender'].isin(['male', 'female', 'brand'])]
df['combined_text'] = df['combined_text'].fillna('')

# ==========================================
# 2. 训练 Word2Vec 模型
# ==========================================
print("正在训练 Word2Vec 模型 (这可能需要几秒钟)...")

# 简单的分词处理
tokenized_text = [simple_preprocess(text) for text in df['combined_text']]

# 训练 Word2Vec
# vector_size=100: 向量维度
# window=5: 上下文窗口大小
# min_count=2: 忽略出现次数少于2次的词
w2v_model = Word2Vec(sentences=tokenized_text, vector_size=100, window=5, min_count=2, workers=4, seed=42)

def get_sentence_vector(tokens, model):
    """计算句子的平均词向量"""
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

print("正在生成文本向量特征...")
X_text = np.array([get_sentence_vector(tokens, w2v_model) for tokens in tokenized_text])

# ==========================================
# 3. 提取结构化特征 (与之前保持一致)
# ==========================================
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
struct_feats.append(np.log1p(df['tweet_count'].fillna(0).values).reshape(-1,1))
struct_feats.append(np.log1p(df['fav_number'].fillna(0).values).reshape(-1,1))
struct_feats.append(df[['link_color_r','link_color_g','link_color_b']].fillna(0).values)
sidebar_rgb = np.array(df['sidebar_color'].fillna('000000').apply(hex_to_rgb_norm).tolist())
struct_feats.append(sidebar_rgb)
ages = df['created'].apply(parse_account_age).values.reshape(-1,1)
struct_feats.append(ages)
tz_enc = LabelEncoder().fit_transform(df['user_timezone'].fillna('Unknown').astype(str)).reshape(-1,1)
struct_feats.append(tz_enc)

X_struct = np.hstack(struct_feats)
# 归一化 (Word2Vec 输出可能有负数，但结构化特征建议归一化)
# 注意：GaussianNB 可以处理负数，所以这里只归一化结构化特征
X_struct = MinMaxScaler().fit_transform(X_struct)

# ==========================================
# 4. 特征拼接
# ==========================================
# Word2Vec 向量 (X_text) + 结构化向量 (X_struct)
X = np.hstack([X_text, X_struct])

# 标签编码
le = LabelEncoder()
y = le.fit_transform(df['gender'])
target_names = le.classes_

# ==========================================
# 5. 模型训练与评估
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Naive Bayes': GaussianNB(), # Word2Vec 是连续值，且可能有负数，使用 GaussianNB
    'Logistic Regression': LogisticRegression(max_iter=2000),
    'SVM': SVC(kernel='linear', probability=True),
}

if HAS_XGB:
    models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

results = {}
print("\n开始训练模型 (Word2Vec + Metadata)...")

for name, model in models.items():
    print(f"正在训练 {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")

# ==========================================
# 6. 绘制对比图 (折线图风格)
# ==========================================
print("\n绘制准确率对比图...")
plt.figure(figsize=(10, 6))

model_names = list(results.keys())
accuracies = list(results.values())

# 样式设置：深绿色代表 Word2Vec，方形标记
plt.plot(model_names, accuracies, marker='s', markersize=10, linestyle='-', linewidth=3, 
         color="#ce4914", markerfacecolor='#ce4914', markeredgecolor='#ce4914')

plt.title('Word2Vec', fontsize=14, pad=20)
plt.ylabel('Accuracy', fontsize=12)
plt.xlabel('Models', fontsize=12)

# 动态 Y 轴范围
plt.ylim(min(accuracies) - 0.02, max(accuracies) + 0.03)
plt.grid(True, linestyle=':', alpha=0.6)

# 数值标注
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.005, f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('./output/img/model_comparison_word2vec.png')
print("图表已保存为 ./output/img/model_comparison_word2vec.png")