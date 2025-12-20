import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from datetime import datetime
from tqdm import tqdm
import re
import os

# ==========================================
# 1. 配置与工具函数
# ==========================================
CONFIG = {
    'model_name': 'roberta-base',
    'max_len': 128,
    'batch_size': 32,
    'metadata_dim': 64,
    'fusion_output_dim': 128,
    'num_classes': 3,    # gender: male, female, brand
    'learning_rate': 1e-5,
    'epochs': 3          # 训练轮数
}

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

# ==========================================
# 2. Dataset
# ==========================================
class TwitterUserDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len, timezone_encoder=None, scaler=None, is_train=True):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # 标签映射
        self.label_map = {'male': 0, 'female': 1, 'brand': 2}
        # 处理未知标签，设为 -1 (训练时会忽略或报错，这里假设数据已清洗)
        self.labels = self.data['gender'].map(self.label_map).fillna(0).astype(int).values

        # --- Metadata 预处理 ---
        # 1. 颜色
        sidebar_rgb = self.data['sidebar_color'].apply(hex_to_rgb_norm).tolist()
        self.sidebar_rgb = np.array(sidebar_rgb, dtype=np.float32)
        
        if 'link_color_r' in self.data.columns:
            self.link_rgb = self.data[['link_color_r', 'link_color_g', 'link_color_b']].fillna(0).values.astype(np.float32)
        else:
            self.link_rgb = np.zeros((len(self.data), 3), dtype=np.float32)

        # 2. 数值 (Log变换)
        self.tweet_count = np.log1p(self.data['tweet_count'].fillna(0).astype(float).values)
        self.fav_number = np.log1p(self.data['fav_number'].fillna(0).astype(float).values)
        
        # 3. 账号年龄 (标准化)
        ages = self.data['created'].apply(parse_account_age).values.reshape(-1, 1)
        if is_train and scaler is None:
            self.scaler = StandardScaler()
            self.account_age = self.scaler.fit_transform(ages).flatten()
        else:
            self.scaler = scaler
            self.account_age = self.scaler.transform(ages).flatten()

        # 4. 时区 (LabelEncoding)
        tz_data = self.data['user_timezone'].fillna('Unknown').astype(str).values
        if is_train and timezone_encoder is None:
            self.timezone_encoder = LabelEncoder()
            self.timezone_ids = self.timezone_encoder.fit_transform(tz_data)
        else:
            self.timezone_encoder = timezone_encoder
            # 处理未见过的类别 -> 映射到 'Unknown' 或第一个类别
            known = set(self.timezone_encoder.classes_)
            # 简单处理：如果未知，就用 transform([classes_[0]])[0]
            default_cls = self.timezone_encoder.classes_[0]
            tz_data = [x if x in known else default_cls for x in tz_data]
            self.timezone_ids = self.timezone_encoder.transform(tz_data)
            
        self.num_timezones = len(self.timezone_encoder.classes_)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        text = str(self.data.iloc[index]['combined_text'])
        inputs = self.tokenizer.encode_plus(
            text, None, add_special_tokens=True, max_length=self.max_len,
            padding='max_length', truncation=True, return_token_type_ids=True
        )

        meta_numerical = np.concatenate([
            self.sidebar_rgb[index], self.link_rgb[index],
            [self.tweet_count[index]], [self.fav_number[index]], [self.account_age[index]]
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
# 3. 模型定义
# ==========================================
class UserProfileModel(nn.Module):
    def __init__(self, num_timezones, numerical_feature_dim):
        super(UserProfileModel, self).__init__()
        self.roberta = RobertaModel.from_pretrained(CONFIG['model_name'])
        self.text_drop = nn.Dropout(0.3)
        
        self.tz_embedding = nn.Embedding(num_timezones, 16)
        
        mlp_input_dim = numerical_feature_dim + 16
        self.meta_mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, CONFIG['metadata_dim']),
            nn.ReLU()
        )

        fusion_input_dim = 768 + CONFIG['metadata_dim']
        self.user_profile_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, CONFIG['fusion_output_dim']),
            nn.Tanh()
        )
        self.classifier = nn.Linear(CONFIG['fusion_output_dim'], CONFIG['num_classes'])

    def forward(self, ids, mask, token_type_ids, meta_numerical, meta_timezone):
        _, pooler_output = self.roberta(ids, attention_mask=mask, token_type_ids=token_type_ids, return_dict=False)
        text_feat = self.text_drop(pooler_output)

        tz_emb = self.tz_embedding(meta_timezone)
        meta_input = torch.cat((meta_numerical, tz_emb), dim=1)
        meta_feat = self.meta_mlp(meta_input)

        combined = torch.cat((text_feat, meta_feat), dim=1)
        user_vector = self.user_profile_layer(combined)
        logits = self.classifier(user_vector)
        
        return logits, user_vector

# ==========================================
# 4. 训练与生成流程
# ==========================================
def train_model(model, train_loader, device, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc="Training", leave=False):  # 加入tqdm
           ids = batch['ids'].to(device)
           mask = batch['mask'].to(device)
           token_type_ids = batch['token_type_ids'].to(device)
           meta_numerical = batch['meta_numerical'].to(device)
           meta_timezone = batch['meta_timezone'].to(device)
           targets = batch['targets'].to(device)

           optimizer.zero_grad()
           logits, _ = model(ids, mask, token_type_ids, meta_numerical, meta_timezone)
           
           loss = criterion(logits, targets)
           loss.backward()
           optimizer.step()
           
           total_loss += loss.item()
    return total_loss / len(train_loader)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 读取数据
    print("Loading data...")
    try:
        df = pd.read_csv('data.csv')
        df['combined_text'] = df['combined_text'].fillna('')
        # 简单清洗：确保有标签
        df = df[df['gender'].isin(['male', 'female', 'brand'])]
    except Exception as e:
        print(f"Error: {e}")
        return

    tokenizer = RobertaTokenizer.from_pretrained(CONFIG['model_name'])

    # 2. 划分训练集 (用于训练模型) 和 全量集 (用于生成画像)
    # 我们用 80% 的数据来训练模型，让它学会提取特征
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['gender'])
    
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    # 创建 Dataset
    train_dataset = TwitterUserDataset(train_df, tokenizer, CONFIG['max_len'], is_train=True)
    # 验证集复用训练集的 encoder/scaler
    val_dataset = TwitterUserDataset(val_df, tokenizer, CONFIG['max_len'], 
                                     timezone_encoder=train_dataset.timezone_encoder,
                                     scaler=train_dataset.scaler, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    
    # 初始化模型
    numerical_dim = 9 
    model = UserProfileModel(train_dataset.num_timezones, numerical_dim)
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = nn.CrossEntropyLoss()

    # 3. 开始训练 (Training Loop)
    print("\n" + "="*30)
    print("开始训练模型 (Training Phase)")
    print("="*30)
    
    for epoch in range(CONFIG['epochs']):
        avg_loss = train_model(model, train_loader, device, optimizer, criterion)
        print(f"Epoch {epoch+1}/{CONFIG['epochs']} - Loss: {avg_loss:.4f}")

    # 4. 生成全量用户画像 (Inference Phase)
    print("\n" + "="*30)
    print("生成全量用户画像 (Inference Phase)")
    print("="*30)
    
    # 创建全量 Dataset (注意：要用训练好的 scaler 和 encoder)
    full_dataset = TwitterUserDataset(df, tokenizer, CONFIG['max_len'],
                                      timezone_encoder=train_dataset.timezone_encoder,
                                      scaler=train_dataset.scaler, is_train=False)
    
    full_loader = DataLoader(full_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    all_user_vectors = []
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(full_loader):
            if i % 20 == 0: print(f"Generating batch {i}/{len(full_loader)}...")
            
            ids = batch['ids'].to(device)
            mask = batch['mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            meta_numerical = batch['meta_numerical'].to(device)
            meta_timezone = batch['meta_timezone'].to(device)
            
            _, user_vectors = model(ids, mask, token_type_ids, meta_numerical, meta_timezone)
            all_user_vectors.append(user_vectors.cpu().numpy())

    final_profiles = np.vstack(all_user_vectors)
    print(f"Done! Shape: {final_profiles.shape}")
    
    # 保存
    df['user_vector'] = list(final_profiles)
    df.to_csv('./output/vector/data_with_profiles.csv', index=False)
    print("Saved to ./output/vector/data_with_profiles.csv")

if __name__ == "__main__":
    main()