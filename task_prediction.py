import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import re
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def parse_vector_string(s):
    """
    将 CSV 中的字符串向量 "[0.1 0.2 ...]" 解析为 numpy 数组。
    """
    try:
        s = s.replace('[', '').replace(']', '')
        s = re.sub(r'\s+', ' ', s).strip()
        return np.fromstring(s, sep=' ')
    except Exception as e:
        return np.zeros(768) # BERT base size, adjust if needed

def load_data(filepath):
    print(f"正在读取数据: {filepath} ...")
    df = pd.read_csv(filepath)
    
    print("正在解析用户向量...")
    X = np.stack(df['user_vector'].apply(parse_vector_string).values)
    y = df['gender']
    
    print(f"特征矩阵形状: {X.shape}")
    return X, y

def main():
    input_file = './output/vector/data_with_profiles.csv'
    
    try:
        X, y = load_data(input_file)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        return

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    models = {
        'NB': GaussianNB(),
        'LR': LogisticRegression(max_iter=2000),
        'SVM': SVC(),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }


    results = {}
    y_preds = {}
    print("\n开始训练模型 (BERT Embeddings)...")
    for name, model in models.items():
        print(f"正在训练 {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        y_preds[name] = y_pred
        print(f"{name} 准确率: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 绘制准确率对比图
    names = list(results.keys())
    values = list(results.values())

    plt.figure(figsize=(10, 6))
    plt.plot(names, values, marker='s', linestyle='-', color="#045209", linewidth=2, markersize=8)
    for i, v in enumerate(values):
        plt.text(i, v + 0.001, f'{v:.4f}', ha='center', va='bottom', fontsize=12)
    plt.title('BERT + MLP', fontsize=16)
    plt.xlabel('Models', fontsize=16)
    plt.ylabel('Accuracy', fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(min(values) - 0.05, max(values) + 0.05)
    output_img = './output/img/task_prediction_bert_comparison.png'
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"\n结果图表已保存为: {output_img}")

    # 选取最高准确率模型，绘制混淆矩阵
    best_model_name = max(results, key=results.get)
    best_y_pred = y_preds[best_model_name]
    print(f"\n最高准确率模型: {best_model_name}, 准确率: {results[best_model_name]:.4f}")

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, best_y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'混淆矩阵 - {best_model_name}')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()