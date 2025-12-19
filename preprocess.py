import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize

# 如果是第一次使用 nltk，需要下载分词数据
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

def clean_text(text):
    """
    清洗文本函数：
    1. 去除 URL
    2. 去除 @提及
    3. 去除非 ASCII 字符
    4. 分词
    """
    if not isinstance(text, str):
        return []
    
    # 1. 去除 URL (http/https 开头)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # 2. 去除 @提及 (以 @ 开头，后面跟字母数字下划线)
    text = re.sub(r'@\w+', '', text)
    
    # 3. 去除非 ASCII 字符 (保留标准键盘字符)
    # 方法：编码为 ascii 并忽略错误，再解码回来
    text = text.encode("ascii", errors="ignore").decode()
    
    # 4. 分词 (这里使用 nltk，也可以简单使用 text.split())
    # 先转小写以统一格式
    tokens = word_tokenize(text.lower())
    
    return tokens

def process_data(input_file, output_file):
    print(f"正在读取文件: {input_file} ...")
    # 读取数据，注意编码，如果报错尝试 encoding='latin1'
    try:
        df = pd.read_csv(input_file, encoding='latin1')
    except:
        df = pd.read_csv(input_file) # 尝试默认 utf-8

    original_count = len(df)
    print(f"原始数据行数: {original_count}")

    # --- 步骤 1: 过滤 gender:confidence < 0.8 ---
    # 确保该列是数值类型
    if 'gender:confidence' in df.columns:
        df['gender:confidence'] = pd.to_numeric(df['gender:confidence'], errors='coerce')
        df = df[df['gender:confidence'] >= 0.8]
    else:
        print("警告: 未找到 'gender:confidence' 列，跳过此过滤步骤。")

    filtered_count = len(df)
    print(f"过滤 confidence < 0.8 后的行数: {filtered_count} (删除了 {original_count - filtered_count} 行)")

    # --- 步骤 2: 去除 profileimg 列 ---
    if 'profileimage' in df.columns:
        df = df.drop(columns=['profileimage'])
        print("已删除 'profileimage' 列。")
    
    # --- 步骤 3: 文本清洗 (针对 description 或 text 列) ---
    # 假设主要文本在 'description' 或 'text' 列中，这里以 'description' 为例
    # 如果你的文本列叫 'text'，请修改下面的 target_col
    target_col = 'description' 
    if 'text' in df.columns:
        target_col = 'text'
    
    if target_col in df.columns:
        print(f"正在清洗 '{target_col}' 列 (去除URL, @, 非ASCII, 分词)...")
        # 应用清洗函数
        # 注意：清洗后这一列将变成列表形式 ['word1', 'word2']
        df[f'cleaned_{target_col}'] = df[target_col].apply(clean_text)
        
        # 如果你想把清洗后的结果覆盖原列，取消下面这行的注释
        # df[target_col] = df[f'cleaned_{target_col}']
    else:
        print(f"警告: 未找到文本列 '{target_col}' 进行清洗。")

    # --- 步骤 4: 保存文件 ---
    print(f"正在保存到: {output_file} ...")
    # 保存时，如果分词结果是列表，保存为 CSV 会变成字符串形式的列表 "['a', 'b']"
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    print("-" * 30)
    print("处理完成！")
    print(f"最终数据形状: {df.shape}")
    print(f"前 5 行预览:")
    print(df[[f'cleaned_{target_col}', 'gender', 'gender:confidence']].head() if f'cleaned_{target_col}' in df.columns else df.head())

# --- 执行 ---
# 请将这里的文件名替换为你实际的文件路径
input_csv = 'twitter.csv'  # 输入文件名
output_csv = 'cleaned_data.csv'                 # 输出文件名

# 为了演示，如果文件不存在，我会创建一个模拟数据
import os
if not os.path.exists(input_csv):
    print("未找到输入文件，正在创建模拟数据用于演示...")
    data = {
        'gender': ['male', 'female', 'brand', 'male', 'female'],
        'gender:confidence': [1.0, 0.5, 1.0, 0.9, 0.85],
        'description': [
            'I love coding! Check out my blog: http://example.com @user123',
            'Just a girl living in a digital world. #happy',
            'Official account for BrandX. Visit www.brandx.com',
            'Café lover ☕. Python developer.', # 包含非ASCII
            'Artist & Designer.'
        ],
        'profileimg': ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg', 'img5.jpg']
    }
    pd.DataFrame(data).to_csv(input_csv, index=False)

process_data(input_csv, output_csv)