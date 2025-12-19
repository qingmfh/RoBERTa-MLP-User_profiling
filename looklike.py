import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re

# 1. 准备数据
def parse_vector(vec_str):
    if isinstance(vec_str, str):
        # 处理可能的字符串格式，例如 "[0.1, 0.2, ...]"
        # 移除换行符和多余空格
        vec_str = vec_str.strip('[]').replace('\n', ' ')
        vec_str = re.sub(r'\s+', ' ', vec_str).strip()
        return np.fromstring(vec_str, sep=' ')
    return vec_str

print("正在读取数据...")
df = pd.read_csv('data_with_profiles.csv')

# 确保向量列被正确解析
try:
    if isinstance(df['user_vector'].iloc[0], str):
        print("正在解析向量字符串...")
        df['user_vector'] = df['user_vector'].apply(parse_vector)
except Exception as e:
    print(f"向量解析提示: {e}")

# 构建特征矩阵 (N_users x Embedding_dim)
# 过滤掉解析失败的行（如果有）
valid_mask = df['user_vector'].apply(lambda x: isinstance(x, np.ndarray) and len(x) > 0)
df = df[valid_mask].reset_index(drop=True)

user_embeddings = np.stack(df['user_vector'].values)
# 使用 _unit_id 作为用户唯一标识
user_ids = df['_unit_id'].values 

print(f"用户嵌入矩阵形状: {user_embeddings.shape}")

# 2. 定义推荐函数 (Look-alike)
def get_lookalike_users(query_user_index, top_k=5):
    """
    给定一个用户的索引，返回 Top-K 相似用户的索引和相似度分数
    """
    # 获取查询用户的向量 (1, dim)
    query_vec = user_embeddings[query_user_index].reshape(1, -1)
    
    # 计算与所有用户的余弦相似度
    sim_scores = cosine_similarity(query_vec, user_embeddings).flatten()
    
    # 获取 Top-K (排除自己)
    top_indices = sim_scores.argsort()[-(top_k+1):][::-1]
    
    result_indices = [i for i in top_indices if i != query_user_index][:top_k]
    result_scores = [sim_scores[i] for i in result_indices]
    
    return result_indices, result_scores

# 3. 定义评估指标函数
def evaluate_consistency(query_idx, rec_indices):
    """
    计算推荐结果与查询用户的一致性
    """
    query_user = df.iloc[query_idx]
    rec_users = df.iloc[rec_indices]
    
    metrics = {}
    
    # A. 标签一致性 (Label Consistency)
    # 检查 gender 列 (包含 male, female, brand)
    if pd.notna(query_user['gender']):
        same_gender_count = rec_users[rec_users['gender'] == query_user['gender']].shape[0]
        metrics['label_consistency'] = same_gender_count / len(rec_indices)
    else:
        metrics['label_consistency'] = None 

    # B. 文本/关键词重合度 (Text Consistency)
    # 使用 description 列
    def get_tokens(text):
        if pd.isna(text): return set()
        # 简单分词
        return set(str(text).lower().split())

    q_tokens = get_tokens(query_user['description'])
    
    jaccard_scores = []
    for _, row in rec_users.iterrows():
        r_tokens = get_tokens(row['description'])
        if not q_tokens or not r_tokens:
            jaccard_scores.append(0)
            continue
        intersection = len(q_tokens.intersection(r_tokens))
        union = len(q_tokens.union(r_tokens))
        jaccard_scores.append(intersection / union if union > 0 else 0)
    
    metrics['avg_text_jaccard'] = np.mean(jaccard_scores)
    
    return metrics

# 4. 执行测试：随机抽取 3 个用户进行 Look-alike 推荐
np.random.seed(0)
# 确保索引在范围内
sample_indices = np.random.choice(len(df), 5, replace=False)

print("\n" + "="*50)
print("Look-alike 推荐结果展示")
print("="*50)

overall_metrics = {'label': [], 'text': []}

for idx in sample_indices:
    rec_indices, scores = get_lookalike_users(idx, top_k=5)
    metrics = evaluate_consistency(idx, rec_indices)
    
    if metrics['label_consistency'] is not None: 
        overall_metrics['label'].append(metrics['label_consistency'])
    overall_metrics['text'].append(metrics['avg_text_jaccard'])

    # 打印详细结果
    query_u = df.iloc[idx]
    print(f"\n[查询用户] ID: {query_u['_unit_id']}")
    print(f"  - 标签: {query_u['gender']}")
    print(f"  - 描述: {str(query_u['description'])[:50]}...")
    
    print(f"  -> [推荐 Top-5 相似用户]:")
    rec_users = df.iloc[rec_indices]
    for i, (r_idx, row) in enumerate(rec_users.iterrows()):
        print(f"     {i+1}. Sim: {scores[i]:.4f} | 标签: {row['gender']} | 描述: {str(row['description'])[:40]}...")
    
    print(f"  -> [一致性评估]: 标签一致性: {metrics['label_consistency']:.2f}, 文本相似度: {metrics['avg_text_jaccard']:.4f}")

print("\n" + "="*50)
print("整体评估总结 (基于随机样本)")
print(f"平均标签一致性 (Label Consistency): {np.mean(overall_metrics['label']):.4f}")
print(f"平均文本相似度 (Text Jaccard): {np.mean(overall_metrics['text']):.4f}")