import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tqdm import tqdm
from collections import Counter
from datetime import datetime

# 1. 数据准备
df = pd.read_csv('data.csv')
df = df[df['gender'].isin(['male', 'female', 'brand'])]
df['combined_text'] = df['combined_text'].fillna('')

# 2. 文本分词与编码
from keras_preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

max_words = 5000
max_len = 40

tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
tokenizer.fit_on_texts(df['combined_text'])
sequences = tokenizer.texts_to_sequences(df['combined_text'])
X_text = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

# 3. 结构化特征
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
X_struct = StandardScaler().fit_transform(X_struct)

# 4. 标签
y = LabelEncoder().fit_transform(df['gender'])

# 5. 划分训练/测试集
X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = train_test_split(
    X_text, X_struct, y, test_size=0.2, random_state=42, stratify=y
)

# 6. PyTorch Dataset
class TwitterDataset(Dataset):
    def __init__(self, X_text, X_struct, y):
        self.X_text = torch.LongTensor(X_text)
        self.X_struct = torch.FloatTensor(X_struct)
        self.y = torch.LongTensor(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X_text[idx], self.X_struct[idx], self.y[idx]

train_ds = TwitterDataset(X_text_train, X_struct_train, y_train)
test_ds = TwitterDataset(X_text_test, X_struct_test, y_test)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

# 7. LSTM+MLP模型
class LSTMUserProfile(nn.Module):
    def __init__(self, vocab_size, embed_dim, lstm_hidden, struct_dim, out_dim=128, num_classes=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True)
        self.fc_struct = nn.Linear(struct_dim, 32)
        self.fc_fusion = nn.Linear(lstm_hidden+32, out_dim)
        self.classifier = nn.Linear(out_dim, num_classes)
    def forward(self, x_text, x_struct):
        emb = self.embedding(x_text)
        _, (h_n, _) = self.lstm(emb)
        text_feat = h_n[-1]
        struct_feat = torch.relu(self.fc_struct(x_struct))
        fusion = torch.cat([text_feat, struct_feat], dim=1)
        user_vec = torch.relu(self.fc_fusion(fusion))
        logits = self.classifier(user_vec)
        return logits, user_vec

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMUserProfile(
    vocab_size=min(max_words, len(tokenizer.word_index)+1),
    embed_dim=128,
    lstm_hidden=64,
    struct_dim=X_struct.shape[1],
    out_dim=128,
    num_classes=3
).to(device)

# 8. 训练
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(20):
    model.train()
    total_loss = 0
    for x_text, x_struct, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        x_text, x_struct, y = x_text.to(device), x_struct.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(x_text, x_struct)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} loss: {total_loss/len(train_loader):.4f}")

# 9. 性别预测评估
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for x_text, x_struct, y in test_loader:
        x_text, x_struct = x_text.to(device), x_struct.to(device)
        logits, _ = model(x_text, x_struct)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.numpy())
print(classification_report(all_labels, all_preds, target_names=['male','female','brand']))

# 10. 全量用户画像向量
full_y = LabelEncoder().fit_transform(df['gender']) 
full_ds = TwitterDataset(X_text, X_struct, full_y)
full_loader = DataLoader(full_ds, batch_size=32, shuffle=False) # 关键：shuffle=False 保证顺序一致

user_vectors = []
model.eval()
with torch.no_grad():
    for x_text, x_struct, _ in tqdm(full_loader, desc="Generating Profiles"):
        x_text, x_struct = x_text.to(device), x_struct.to(device)
        _, user_vec = model(x_text, x_struct)
        user_vectors.append(user_vec.cpu().numpy())

user_vectors = np.vstack(user_vectors)

# 检查长度是否匹配
if len(user_vectors) == len(df):
    df['user_vector'] = list(user_vectors)
    df.to_csv('data_with_profiles_lstm.csv', index=False)
    np.save('user_profiles_lstm.npy', user_vectors)
    print(f'成功保存 {len(user_vectors)} 个用户画像向量。')
else:
    print(f"错误：向量长度({len(user_vectors)})与数据行数({len(df)})不匹配！")