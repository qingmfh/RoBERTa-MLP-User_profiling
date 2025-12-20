import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import LabelEncoder
import re

# ==========================================
# 1. 数据加载与解析
# ==========================================
def parse_vector_string(s):
    """解析 CSV 中存储的 numpy 数组字符串"""
    try:
        s = str(s).strip()
        s = s.replace('[', '').replace(']', '')
        s = s.replace('\n', ' ')
        s = re.sub(r'\s+', ' ', s)
        return np.fromstring(s, sep=' ')
    except:
        return None

def load_data(filepath):
    print(f"正在读取数据: {filepath} ...")
    df = pd.read_csv(filepath)
    
    # 过滤掉没有标签的数据
    df = df.dropna(subset=['gender'])
    
    # 解析向量
    print("正在解析向量...")
    df['vector_parsed'] = df['user_vector'].apply(parse_vector_string)
    
    # 移除解析失败的行
    df = df.dropna(subset=['vector_parsed'])
    
    # 转换为矩阵
    X = np.stack(df['vector_parsed'].values)
    y = df['gender'].values
    
    print(f"有效样本数: {len(X)}")
    return X, y, df

# ==========================================
# 2. 聚类质量评估
# ==========================================
def evaluate_metrics(X, y):
    print("\n" + "="*40)
    print("正在计算聚类指标 (基于真实标签)...")
    print("="*40)
    
    # 将文本标签转换为数字 (Silhouette 需要数字标签)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 1. Silhouette Score (轮廓系数)
    # 越接近 1 越好。0 附近表示重叠，负数表示分错了。
    sil_score = silhouette_score(X, y_encoded)
    print(f"Silhouette Score (轮廓系数): {sil_score:.4f}")
    print("  -> 解释: 衡量簇的紧密度和分离度。>0.1 说明有一定结构，>0.5 说明结构非常清晰。")

    # 2. Davies-Bouldin Index (DBI)
    # 越低越好。
    db_score = davies_bouldin_score(X, y_encoded)
    print(f"Davies-Bouldin Index (DBI):  {db_score:.4f}")
    print("  -> 解释: 衡量簇内距离与簇间距离的比值。越低越好。")

# ==========================================
# 3. 可视化 (t-SNE)
# ==========================================
def visualize_clusters(X, y, output_file='user_clusters_tsne.png'):
    print("\n" + "="*40)
    print("正在运行 t-SNE 降维可视化 (这可能需要几分钟)...")
    print("="*40)
    
    # 初始化 t-SNE
    # perplexity: 邻居数量，通常 5-50。数据量大时可调大。
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    
    X_2d = tsne.fit_transform(X)
    
    # 创建绘图 DataFrame
    plot_df = pd.DataFrame({
        'x': X_2d[:, 0],
        'y': X_2d[:, 1],
        'Label': y
    })
    
    # 绘图
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        data=plot_df,
        x='x', y='y',
        hue='Label',
        palette='viridis', # 颜色主题
        alpha=0.7,         # 透明度
        s=60               # 点的大小
    )
    
    plt.title('User Profile Embeddings Visualization (t-SNE)', fontsize=16)
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.legend(title='Gender/Category')
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"可视化图表已保存为: {output_file}")
    plt.show()

def main():
    input_file = './data/data_with_profiles.csv'
    
    try:
        X, y, _ = load_data(input_file)
        
        # 1. 计算指标
        evaluate_metrics(X, y)
        
        # 2. 可视化
        visualize_clusters(X, y)
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    main()