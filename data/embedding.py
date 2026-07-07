import gc
import os
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# --- 設定項目 ---
INPUT_DIR = "./text_outputs" # 先ほど整形したフォルダ
OUTPUT_DIR = "./embedding_model"

# 保存先フォルダの作成
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_texts():
    """フォルダ内のテキストファイルを読み込み、ファイル名と中身のリストを返す"""
    if not os.path.exists(INPUT_DIR):
        print(f"エラー: {INPUT_DIR} が存在しません。")
        return [], []
        
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.txt')])
    texts = []
    filenames = []
    
    for fname in files:
        path = os.path.join(INPUT_DIR, fname)
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            # 埋め込みモデルの入力にするため、1ファイルの中身を1つの文字列に結合
            content = f.read().strip()
            if content: # 空のファイルは除外
                texts.append(content)
                filenames.append(fname)
                
    return filenames, texts

def main():
    # 1. テキストデータの読み込み
    print("テキストファイルを読み込んでいます...")
    filenames, texts = load_texts()
    total_docs = len(texts)
    print(f"合計 {total_docs} 件のテキストを検出しました。")
    
    if total_docs == 0:
        return

    # 後でどのベクトルがどのファイルのものか紐付けるため、ファイル名一覧を保存
    np.save(os.path.join(OUTPUT_DIR, "filenames.npy"), filenames)

    # 2. 各モデルの定義（Hugging FaceのモデルID）
    models_info = {
        "bge-m3": "BAAI/bge-m3",
        "multilingual-e5-large": "intfloat/multilingual-e5-large",
        # "ruri-base": "cl-nagoya/ruri-base" # Ruri v3の代表的な largeバリアント
    }

    # 3. 順次埋め込み処理（ベクトル化）を実行
    for model_key, model_id in models_info.items():
        print(f"\n--- {model_key} の処理を開始します ---")
        
        # モデルのロード（自動的にキャッシュ/ダウンロードされます）
        # ※GPUが使える環境（CUDA）であれば自動でGPUが使われます
        model = SentenceTransformer(model_id)
        
        # モデルごとの特殊ルール（プロンプト等）の適用
        processed_texts = []
        if model_key == "multilingual-e5-large":
            # e5-largeは、事前処理（ドキュメント側）のテキストの先頭に必ず "passage: " が必要
            print("※ mE5用のプレフィックス(passage: )を付与しています...")
            processed_texts = [f"passage: {t}" for t in texts]
        else:
            # BGE-M3 と Ruri はそのままのテキストでOK
            processed_texts = texts

        # ベクトル化の実行
        # batch_sizeはPCのスペック（VRAM/RAM）に合わせて調整してください（16〜64推奨）
        print("ベクトル変換（推論）を実行中...")
        embeddings = model.encode(
            processed_texts,
            batch_size=4,
            show_progress_bar=True, # tqdmの進捗バーが自動で出ます
            normalize_embeddings=True # 類似度計算（コサイン類似度）をしやすくするため正規化
        )
        
        # 結果をNumPy配列として保存
        output_file = os.path.join(OUTPUT_DIR, f"vectors_{model_key}.npy")
        np.save(output_file, embeddings)
        print(f"保存完了: {output_file} (形状: {embeddings.shape})")

    print("\nすべてのモデルでの埋め込み処理が正常に完了しました！")

    # ★ 1つのモデルが終わるたびに、メモリを完全に解放する
    del model
    del embeddings
    gc.collect()
    torch.cuda.empty_cache()  # GPUのキャッシュを空にする

if __name__ == "__main__":
    main()