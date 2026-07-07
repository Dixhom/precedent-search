import os
import re
from tqdm import tqdm

# --- 設定項目 ---
INPUT_DIR = "./text_outputs"
OUTPUT_DIR = "./text_formatted"

# 数字だけの行にマッチする正規表現パターン
NUMERIC_LINE_PATTERN = re.compile(r'^\d+$')

def main():
    # 保存先フォルダの作成
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 入力フォルダの存在チェック
    if not os.path.exists(INPUT_DIR):
        print(f"エラー: 入力フォルダ '{INPUT_DIR}' が存在しません。")
        return
        
    # 対象のテキストファイル一覧を取得（.txt のみ）
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.txt')]
    total_files = len(files)
    
    if total_files == 0:
        print("処理対象のテキストファイルが見つかりませんでした。")
        return
        
    print(f"総ファイル数: {total_files} 件 の整形を開始します。")
    
    # シンプルなforループにtqdmをかませるだけで、自動で進捗バーが動きます
    for filename in tqdm(files, desc="Formatting"):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)
        
        try:
            # 1. ファイルの読み込み
            with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            # 2. 条件にマッチする行を除外（内包表記で高速に処理）
            formatted_lines = [
                line for line in lines 
                if not NUMERIC_LINE_PATTERN.match(line.rstrip('\r\n'))
            ]
            
            # 3. 新しいフォルダに保存
            with open(output_path, 'w', encoding='utf-8') as f:
                f.writelines(formatted_lines)
                
        except Exception as e:
            # 大量処理中に1つエラーが出ても全体を止めないよう、警告を出して次へ進む
            print(f"\nスキップ: {filename} の処理中にエラーが発生しました: {e}")
            continue

    print("\nすべてのファイルの整形が完了しました！")

if __name__ == "__main__":
    main()