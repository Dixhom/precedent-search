import os
# GPUメモリ断片化対策
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import torch
import numpy as np
from tqdm import tqdm
# ★ SentenceTransformer の代わりに、Hugging Faceの基本クラスをインポート
from transformers import AutoTokenizer, AutoModel

# --- 設定項目 ---
INPUT_DIR = "./text_outputs"
OUTPUT_DIR = "./embedding_model"
BATCH_SIZE = 4  # OOM対策（VRAM 8GB用）

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_texts():
    if not os.path.exists(INPUT_DIR):
        print(f"エラー: {INPUT_DIR} が存在しません。")
        return [], []
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith('.txt')])
    texts = []
    filenames = []
    for fname in files:
        path = os.path.join(INPUT_DIR, fname)
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read().strip()
            if content:
                texts.append(content)
                filenames.append(fname)
    return filenames, texts

def mean_pooling(model_output, attention_mask):
    """モデルの出力（全トークンのベクトル）から、文章全体の平均ベクトルを計算する（重要）"""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def main():
    filenames, texts = load_texts()
    # 10000件くらいあるが、全てembeddingするとサーバーでロードしたときメモリが食い尽くされるので
    # 100件に絞る
    filenames = filenames[:100]
    texts = texts[:100]

    total_docs = len(texts)
    print(f"合計 {total_docs} 件のテキストを検出しました。")
    if total_docs == 0: return

    np.save(os.path.join(OUTPUT_DIR, "filenames.npy"), filenames)

    # ★ 元々やりたかった最高性能の「ruri-large」に戻せます！
    models_info = {
        # "bge-m3": "BAAI/bge-m3",
        # "multilingual-e5-large": "intfloat/multilingual-e5-large",
        "ruri-large": "cl-nagoya/ruri-large"
    }

    # デバイスの決定（GPUが使えるならCUDA、ないならCPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")

    for model_key, model_id in models_info.items():
        print(f"\n--- {model_key} の処理を開始します ---")
        
        # トークナイザーとモデルを直接ロード（ラッパーを通さないのでエラーになりません）
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device)
        model.eval() # 推論モードに設定

        all_embeddings = []

        # テキストをバッチサイズごとに分けて処理
        for i in tqdm(range(0, total_docs, BATCH_SIZE), desc="Embedding"):
            batch_texts = texts[i:i+BATCH_SIZE]
            batch_filenames = filenames[i:i+BATCH_SIZE] # ★ デバッグ用にファイル名も取得

            # e5用のプレフィックス処理
            if model_key == "multilingual-e5-large":
                batch_texts = [f"passage: {t}" for t in batch_texts]

            # ★ 対策：1ファイルがあまりにも長い場合、Python側で文字数を先頭1万文字に強制カットする
            # これにより、トークナイザーが巨大テキストでフリーズするのを防ぎます
            cleaned_batch_texts = []
            for text in batch_texts:
                if len(text) > 10000:
                    cleaned_batch_texts.append(text[:10000])
                else:
                    cleaned_batch_texts.append(text)

            # テキストをトークン（数字の列）に変換
            try:
                encoded_input = tokenizer(
                    cleaned_batch_texts, # ★ カット済みのテキストを渡す
                    padding=True, 
                    truncation=True, 
                    max_length=512,
                    return_tensors='pt'
                ).to(device)

                # 予測（ベクトル抽出）を実行
                with torch.no_grad():
                    model_output = model(**encoded_input)
                    
                embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().numpy())
                
            except Exception as batch_error:
                # 万が一このバッチでエラーが出た場合、原因のファイル名を表示してスキップする
                print(f"\n[エラー発生バッチ] 以下のファイルのいずれかで問題が発生しました:")
                for f_name in batch_filenames:
                    print(f"  - {f_name}")
                print(f"エラー内容: {batch_error}")
                
                # ダミーのゼロベクトルを入れて全体の件数（行列の形状）がズレるのを防ぐ
                dummy = np.zeros((len(batch_texts), 1024), dtype=np.float32)
                all_embeddings.append(dummy)

        # すべてのバッチを1つの巨大な行列（10000, 1024）に結合
        final_embeddings = np.vstack(all_embeddings)
        
        output_file = os.path.join(OUTPUT_DIR, f"vectors_{model_key}.npy")
        np.save(output_file, final_embeddings)
        print(f"保存完了: {output_file} (形状: {final_embeddings.shape})")

        # メモリの完全解放
        del model, tokenizer, all_embeddings, final_embeddings
        gc.collect()
        torch.cuda.empty_cache()

    print("\nすべてのモデルでの埋め込み処理が完全に完了しました！")

if __name__ == "__main__":
    main()