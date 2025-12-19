import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime
import re

# ==========================================
# 1. 配置与工具函数
# ==========================================
CONFIG = {
    'model_name': 'roberta-base',
    'max_len': 128,
    'batch_size': 16,
    'metadata_dim': 64,  # MLP 输出维度
    'fusion_output_dim': 128, # 最终用户画像维度
    'num_classes': 3,    # gender: male, female, brand
    'learning_rate': 2e-5,
    'epochs': 3
}

def hex_to_rgb_norm(hex_str):
    """将 Hex 颜色转换为归一化的 RGB (0-1)"""
    try:
        hex_str = str(hex_str).strip().lstrip('#')
        if len(hex_str) != 6:
            return [0.0, 0.0, 0.0]
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        return [r/255.0, g/255.0, b/255.0]
    except:
        return [0.0, 0.0, 0.0]

def parse_account_age(created_str):
    """计算账号创建至今的天数"""
    try:
        # 格式示例: 12/5/13 1:48
        created_dt = datetime.strptime(str(created_str), "%m/%d/%y %H:%M")
        # 假设当前时间是数据集采集时间，或者固定一个较晚的时间
        ref_date = datetime(2016, 1, 1) 
        delta = ref_date - created_dt
        return max(0, delta.days)
    except:
        return 0

# ==========================================
# 2. 数据预处理与 Dataset
# ==========================================
class TwitterUserDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len, timezone_encoder=None):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.timezone_encoder = timezone_encoder
        
        # 准备标签
        self.label_map = {'male': 0, 'female': 1, 'brand': 2}
        self.labels = self.data['gender'].map(self.label_map).fillna(0).astype(int).values

        # --- 预处理 Metadata ---
        self._preprocess_metadata()

    def _preprocess_metadata(self):
        # 1. 颜色特征 (Sidebar)
        # Link color 已经在之前的步骤处理为 link_color_r/g/b，这里处理 sidebar_color
        sidebar_rgb = self.data['sidebar_color'].apply(hex_to_rgb_norm).tolist()
        self.sidebar_rgb = np.array(sidebar_rgb, dtype=np.float32)
        
        # 获取 link_color (假设数据中已有 link_color_r, link_color_g, link_color_b)
        # 如果没有，需要在此处类似 sidebar 一样处理
        if 'link_color_r' in self.data.columns:
            self.link_rgb = self.data[['link_color_r', 'link_color_g', 'link_color_b']].fillna(0).values.astype(np.float32)
        else:
            # Fallback if columns missing
            self.link_rgb = np.zeros((len(self.data), 3), dtype=np.float32)

        # 2. 数值特征 (Counts & Age)
        # Log 变换处理长尾分布
        self.tweet_count = np.log1p(self.data['tweet_count'].fillna(0).astype(float).values)
        self.fav_number = np.log1p(self.data['fav_number'].fillna(0).astype(float).values)
        
        # 账号年龄
        ages = self.data['created'].apply(parse_account_age).values
        scaler = StandardScaler()
        self.account_age = scaler.fit_transform(ages.reshape(-1, 1)).flatten()

        # 3. 类别特征 (Timezone)
        # 填充缺失值
        tz_data = self.data['user_timezone'].fillna('Unknown').astype(str).values
        if self.timezone_encoder is None:
            self.timezone_encoder = LabelEncoder()
            self.timezone_ids = self.timezone_encoder.fit_transform(tz_data)
        else:
            # 处理未见过的类别
            known_classes = set(self.timezone_encoder.classes_)
            tz_data = [x if x in known_classes else 'Unknown' for x in tz_data]
            self.timezone_ids = self.timezone_encoder.transform(tz_data)
            
        self.num_timezones = len(self.timezone_encoder.classes_)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # --- Text Branch ---
        text = str(self.data.iloc[index]['combined_text'])
        inputs = self.tokenizer.encode_plus(
            text,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True
        )

        # --- Metadata Branch ---
        # 拼接所有数值特征: [sidebar_r, g, b, link_r, g, b, tweet_count, fav_count, age]
        meta_numerical = np.concatenate([
            self.sidebar_rgb[index],
            self.link_rgb[index],
            [self.tweet_count[index]],
            [self.fav_number[index]],
            [self.account_age[index]]
        ]).astype(np.float32)

        return {
            'ids': torch.tensor(inputs['input_ids'], dtype=torch.long),
            'mask': torch.tensor(inputs['attention_mask'], dtype=torch.long),
            'token_type_ids': torch.tensor(inputs['token_type_ids'], dtype=torch.long),
            'meta_numerical': torch.tensor(meta_numerical, dtype=torch.float),
            'meta_timezone': torch.tensor(self.timezone_ids[index], dtype=torch.long),
            'targets': torch.tensor(self.labels[index], dtype=torch.long)
        }

# ==========================================
# 3. 模型定义 (Hybrid Architecture)
# ==========================================
class UserProfileModel(nn.Module):
    def __init__(self, num_timezones, numerical_feature_dim):
        super(UserProfileModel, self).__init__()
        
        # --- Branch 1: Text (RoBERTa) ---
        self.roberta = RobertaModel.from_pretrained(CONFIG['model_name'])
        self.text_drop = nn.Dropout(0.3)
        
        # --- Branch 2: Metadata (MLP) ---
        # Timezone Embedding
        self.tz_embedding = nn.Embedding(num_timezones, 16) # 嵌入到 16 维
        
        # MLP for numerical + embedded features
        # Input dim = numerical_dim + 16 (timezone)
        mlp_input_dim = numerical_feature_dim + 16
        self.meta_mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, CONFIG['metadata_dim']), # Output 64 dim
            nn.ReLU()
        )

        # --- Fusion & Output ---
        # RoBERTa [CLS] (768) + Metadata (64)
        fusion_input_dim = 768 + CONFIG['metadata_dim']
        
        # 用户画像层 (Latent Representation)
        self.user_profile_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, CONFIG['fusion_output_dim']),
            nn.Tanh() # Tanh 常用作 Embedding 输出的激活
        )
        
        # 分类头 (用于训练任务: Gender Classification)
        self.classifier = nn.Linear(CONFIG['fusion_output_dim'], CONFIG['num_classes'])

    def forward(self, ids, mask, token_type_ids, meta_numerical, meta_timezone):
        # 1. Text Branch
        # pooler_output 是 [CLS] token 经过线性层和 Tanh 后的输出
        _, pooler_output = self.roberta(ids, attention_mask=mask, token_type_ids=token_type_ids, return_dict=False)
        text_feat = self.text_drop(pooler_output) # [Batch, 768]

        # 2. Metadata Branch
        tz_emb = self.tz_embedding(meta_timezone) # [Batch, 16]
        # 拼接数值特征和 Embedding
        meta_input = torch.cat((meta_numerical, tz_emb), dim=1)
        meta_feat = self.meta_mlp(meta_input) # [Batch, 64]

        # 3. Fusion
        combined = torch.cat((text_feat, meta_feat), dim=1) # [Batch, 768+64]
        
        # 4. Generate User Profile Vector
        user_vector = self.user_profile_layer(combined) # [Batch, 128] -> 这就是我们要的用户画像！
        
        # 5. Classification (Task specific)
        logits = self.classifier(user_vector)
        
        return logits, user_vector

# ==========================================
# 4. 主程序
# ==========================================

def main():
    # 检查设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 读取数据
    data_path = 'data.csv' 
    print(f"Loading data from {data_path}...")
    try:
        df = pd.read_csv(data_path)
        df['combined_text'] = df['combined_text'].fillna('')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 初始化 Tokenizer
    print("Initializing Tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained(CONFIG['model_name'])

    # 创建 Dataset
    print("Creating Dataset...")
    dataset = TwitterUserDataset(df, tokenizer, CONFIG['max_len'])
    
    numerical_dim = 9 
    num_timezones = dataset.num_timezones
    
    # 初始化模型
    print("Initializing Model...")
    model = UserProfileModel(num_timezones, numerical_dim)
    model.to(device)

    # --- 关键修改：生成并保存所有用户画像 ---
    print("\n正在生成所有用户的画像向量 (这可能需要几分钟)...")
    
    # 使用 shuffle=False 确保生成的向量顺序与 CSV 中的行顺序一致
    inference_loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    all_user_vectors = []
    
    model.eval() # 切换到评估模式
    with torch.no_grad(): # 不计算梯度，节省内存
        for i, batch in enumerate(inference_loader):
            if i % 10 == 0:
                print(f"Processing batch {i}/{len(inference_loader)}...")
                
            ids = batch['ids'].to(device)
            mask = batch['mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            meta_numerical = batch['meta_numerical'].to(device)
            meta_timezone = batch['meta_timezone'].to(device)
            
            # 只取 user_vectors
            _, user_vectors = model(ids, mask, token_type_ids, meta_numerical, meta_timezone)
            
            # 转移到 CPU 并转为 numpy 数组
            all_user_vectors.append(user_vectors.cpu().numpy())

    # 拼接所有 batch 的结果
    final_profiles = np.vstack(all_user_vectors)
    print(f"\n所有用户画像生成完毕！最终形状: {final_profiles.shape}")
    
    # 保存为 .npy 文件 (NumPy 二进制格式，读取速度快)
    save_path = 'user_profiles.npy'
    np.save(save_path, final_profiles)
    print(f"用户画像向量已保存到: {save_path}")
    
    # 也可以选择保存回 CSV (如果数据量不大)
    df['user_vector'] = list(final_profiles)
    df.to_csv('data_with_profiles.csv', index=False)
    print("已将向量合并保存到 data_with_profiles.csv")


if __name__ == "__main__":
    main()
