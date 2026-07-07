import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

# --- 設定項目 ---
EMBEDDING_DIR = "./embedding_model"
EMBEDDING_FILE = "vectors_ruri-large.npy"  # 保存しておいたベクトルデータのファイル名
TEXT_DIR = "./text_outputs"  # 原文テキストの場所

# 1. 保存しておいたベクトルデータとファイル名一覧をロード
print("ベクトルデータを読み込んでいます...")
filenames = np.load(os.path.join(EMBEDDING_DIR, "filenames.npy"), allow_pickle=True)

# 検索に使用するモデルをここで選択
MODEL_KEY = "ruri-large"  # "ruri-large", "bge-m3", "multilingual-e5-large"
MODEL_ID = f"cl-nagoya/{MODEL_KEY}" if MODEL_KEY == "ruri-large" else (
    "BAAI/bge-m3" if MODEL_KEY == "bge-m3" else "intfloat/multilingual-e5-large"
)

# 保存された 10563 件のベクトルをロード
all_embeddings = np.load(os.path.join(EMBEDDING_DIR, f"vectors_{MODEL_KEY}.npy"))

# 2. クエリ（質問）をベクトル化するためのモデル準備
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True).to(device)
model.eval()

def mean_pooling(model_output, attention_mask):
    # model_output[0]は文章を構成する「すべての単語の最新の意味」が綺麗に並んでいるデータ
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def encode_query(query_text):
    """ユーザーの検索クエリを1本のベクトルに変換する"""
    # e5モデルの場合のみ、クエリ側に "query: " プレフィックスが必要
    if MODEL_KEY == "multilingual-e5-large":
        query_text = f"query: {query_text}"
        
    encoded_input = tokenizer([query_text], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
    with torch.no_grad():
        model_output = model(**encoded_input)
    
    embedding = mean_pooling(model_output, encoded_input['attention_mask'])
    embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    return embedding.cpu().numpy()[0]  # 1次元のNumPy配列（1024,）として返す

def search(query_text, top_k=5):
    """検索を実行し、上位k件のファイル名とスコア、本文の冒頭を表示する"""
    # クエリをベクトル化
    query_vector = encode_query(query_text)
    
    # ★ コサイン類似度の計算（NumPyの行列掛け算で全件一瞬で計算）
    # (10563, 1024) × (1024,) = (10563,) のスコア配列ができる
    scores = np.dot(all_embeddings, query_vector)
    
    # スコアが高い順にインデックスを並び替え
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    print(f"\n==========================================")
    print(f"🔍 検索クエリ:「{query_text}」 (Model: {MODEL_KEY})")
    print(f"==========================================")
    
    for rank, idx in enumerate(top_indices, 1):
        filename = filenames[idx]
        score = scores[idx]
        
        # 該当ファイルの本文の冒頭を少し読み込む
        text_path = os.path.join(TEXT_DIR, filename)
        preview = "（本文の読み込みに失敗しました）"
        if os.path.exists(text_path):
            with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
                preview = f.read(200).replace('\n', ' ')  # 最初の200文字を改行なしでプレビュー
                
        print(f"\n【第 {rank} 位】 スコア: {score:.4f}")
        print(f" 📄 ファイル名: {filename}")
        print(f" 📝 本文抜粋  : {preview}...")

# --- 実際の検索実行 ---
if __name__ == "__main__":
    # 試したい検索ワードを入れてみてください
    search_word = "強制執行における第三者異議の訴え"
    search(search_word, top_k=3)