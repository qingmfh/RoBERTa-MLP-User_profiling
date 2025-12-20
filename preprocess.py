import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from datetime import datetime
import os

# NLTK punkt 分词器检查
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def clean_text(text):
    """
    清洗文本函数：去除URL、@、非ASCII、分词
    """
    if not isinstance(text, str):
        return []
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = text.encode("ascii", errors="ignore").decode()
    tokens = word_tokenize(text.lower())
    return tokens

def hex_to_rgb(hex_str):
    try:
        hex_str = str(hex_str).strip()
        if hex_str.startswith('#'):
            hex_str = hex_str[1:]
        if len(hex_str) != 6:
            return -1, -1, -1
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        return r/255.0, g/255.0, b/255.0
    except:
        return -1, -1, -1

def preprocess_and_engineer(input_file, output_file):
    print(f"读取数据: {input_file}")
    try:
        df = pd.read_csv(input_file)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    print(f"原始行数: {len(df)}")

    # 1. 过滤 gender:confidence < 0.8
    if 'gender:confidence' in df.columns:
        df['gender:confidence'] = pd.to_numeric(df['gender:confidence'], errors='coerce')
        df = df[df['gender:confidence'] >= 0.8]
    else:
        print("警告: 未找到 'gender:confidence' 列，跳过此过滤步骤。")

    # 2. 去除 profileimg 列
    if 'profileimage' in df.columns:
        df = df.drop(columns=['profileimage'])

    # 3. 剔除 gender == 'unknown' 和空值
    if 'gender' in df.columns:
        df = df[df['gender'] != 'unknown']
        df = df.dropna(subset=['gender'])

    # 4. 文本清洗
    for col in ['description', 'text']:
        if col in df.columns:
            print(f"清洗 {col} ...")
            df[f'cleaned_{col}'] = df[col].apply(clean_text)
        else:
            print(f"警告: 未找到 {col} 列")

    # 5. 拼接 description 和 text
    df['description'] = df['description'].fillna('') if 'description' in df.columns else ''
    df['text'] = df['text'].fillna('') if 'text' in df.columns else ''
    df['combined_text'] = df['description'].astype(str) + ' ' + df['text'].astype(str)

    # 6. 颜色特征: link_color -> RGB
    if 'link_color' in df.columns:
        rgb_values = df['link_color'].apply(hex_to_rgb)
        df['link_color_r'], df['link_color_g'], df['link_color_b'] = zip(*rgb_values)
    else:
        print("警告: 未找到 link_color 列")

    # 7. 时间特征: tweet_created -> hour_of_day
    if 'tweet_created' in df.columns:
        df['dt_created'] = pd.to_datetime(df['tweet_created'], errors='coerce')
        df['hour_of_day'] = df['dt_created'].dt.hour
        df['hour_of_day'] = df['hour_of_day'].fillna(-1).astype(int)
        df = df.drop(columns=['dt_created'])
    else:
        print("警告: 未找到 tweet_created 列")

    print(f"保存到: {output_file}")
    df.to_csv(output_file, index=False, encoding='utf-8')
    print("处理完成！\n前5行:")
    print(df.head())

if __name__ == "__main__":
    input_csv = './data/twitter.csv'
    output_csv = './data/data.csv'
    if not os.path.exists(input_csv):
        print(f"未找到 {input_csv}，请检查路径！")
    else:
        preprocess_and_engineer(input_csv, output_csv)