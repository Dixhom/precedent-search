import os
import time
import re
import pdfplumber
from tqdm import tqdm
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

# --- 設定項目 ---
DOWNLOAD_DIR = os.path.abspath("./pdf_downloads") # PDFの一時保存先
OUTPUT_DIR = os.path.abspath("./text_outputs")    # テキストファイルの保存先
SEARCH_URL = "https://www.courts.go.jp/hanrei/search4/index.html"

# 保存先フォルダの作成
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Chromeの自動ダウンロード設定
chrome_options = Options()

# chrome_options.add_argument('--headless') # 画面を表示させずに実行したい場合は有効化
chrome_options.add_experimental_option("prefs", {
    "download.default_directory": DOWNLOAD_DIR,
    "download.prompt_for_download": False,
    "plugins.always_open_pdf_externally": True # PDFをブラウザで開かず直接ダウンロードする
})

driver = webdriver.Chrome(options=chrome_options)

def clean_filename(text):
    """ファイル名に使えない記号を削除・置換する"""
    return re.sub(r'[\\/:*?"<>|]', '_', text)

def convert_pdf_to_txt(pdf_path, txt_path):
    """PDFをテキストに変換して保存する"""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            full_text = ""
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
            
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(full_text)
        return True
    except Exception as e:
        print(f"PDF変換エラー ({os.path.basename(pdf_path)}): {e}")
        return False

try:
    # 1. 検索ページにアクセス
    driver.get(SEARCH_URL)
    time.sleep(3) # ページの読み込み待ち
    
    # 【手動操作またはコードで検索条件（令和1年〜）を設定し、検索ボタンを押す】
    print("ブラウザ上で検索条件を入力し、検索結果一覧を表示させてください。")
    input("検索結果が表示されたら、Enterキーを押して自動取得を開始します...")

    # 全体のレコード数
    n_total_records_raw = driver.find_elements(By.CSS_SELECTOR, "div.paging-parts2")[0].text.strip()
    n_total_records = int(n_total_records_raw.split('件中')[0])
    with tqdm(total=n_total_records, desc="判例の取得と変換") as pbar:
        page_count = 1
        while True:
            print(f"--- {page_count}ページ目の処理中 ---")
            time.sleep(5)
            

            # ★修正：実際の裁判所サイトの一覧テーブルのクラス名に合わせる
            # 実際のサイト構造に応じて "table.table_list" から変更します
            # 確実性を高めるため、a要素（詳細リンク）を持つ行をターゲットにするか、適切なクラス名を指定します
            rows = driver.find_elements(By.CSS_SELECTOR, "div.module-sub-page-parts-table table.module-sub-page-fixed-table tbody tr") 
            
            # もし1件も取得できなかった場合のデバッグ用
            if not rows:
                print("警告: 判例の一覧データが見つかりません。セレクタを確認してください。")
            
            for i in range(len(rows)):
                # ページ更新対策で再取得
                current_rows = driver.find_elements(By.CSS_SELECTOR, "div.module-sub-page-parts-table table.module-sub-page-fixed-table tbody tr")
                if i >= len(current_rows):
                    break
                row = current_rows[i]
                
                try:
                    # ★修正：要素のテキスト取得（実際のマークアップに合わせて調整）
                    # 通常、1つのtd内に日付や裁判所名がまとまっている場合、そこから正規表現で抽出するか、列番号を正確に指定します
                    cells = row.find_elements(By.TAG_NAME, "td")
                    if len(cells) < 2:
                        continue
                    
                    date_text = cells[0].text.strip()  # 1列目
                    court_text = cells[1].text.strip() # 2列目
                    
                    filename_base = f"{date_text} {court_text}"
                    filename_base = clean_filename(filename_base)
                    
                    # ★修正：PDFリンクの探し方
                    # 「PDF」というテキストリンク、または特定のアイコン画像をターゲットにする
                    try:
                        pdf_link = row.find_element(By.PARTIAL_LINK_TEXT, "PDF")
                    except:
                        # リンク文字が「PDF」ではない場合、href属性に ".pdf" が含まれるaタグを探す
                        pdf_link = row.find_element(By.CSS_SELECTOR, "a[href$='.pdf']")
                    
                    # --- (中略：ダウンロードとPDF変換の処理はそのまま) ---
                    before_files = set(os.listdir(DOWNLOAD_DIR))
                    driver.execute_script("arguments[0].click();", pdf_link)
                    print(f"ダウンロード開始: {filename_base}")
                    
                    timeout = 30
                    elapsed = 0
                    new_file = None
                    while elapsed < timeout:
                        time.sleep(1)
                        elapsed += 1
                        after_files = set(os.listdir(DOWNLOAD_DIR))
                        diff = after_files - before_files
                        actual_files = [f for f in diff if not f.endswith('.crdownload') and not f.endswith('Zone.Identifier')]
                        if actual_files:
                            new_file = actual_files[0]
                            break
                    
                    if new_file:
                        downloaded_pdf_path = os.path.join(DOWNLOAD_DIR, new_file)
                        output_txt_path = os.path.join(OUTPUT_DIR, f"{filename_base}.txt")
                        if convert_pdf_to_txt(downloaded_pdf_path, output_txt_path):
                            print(f"成功: {output_txt_path}")
                        os.remove(downloaded_pdf_path)
                    else:
                        print(f"タイムアウト: {filename_base}")
                    
                    time.sleep(3)
                    
                except Exception as e:
                    print(f"{i}番目の項目でエラーが発生しました: {e}")
                    continue
                finally:
                    pbar.update(1)
            
            # ★修正：「次へ」ボタンの探し方
            # 裁判所サイトのペーパネーションは「次へ」ではなく「＞」や「次」というボタン、
            # または `class="next"` などが使われていることが多いです。
            try:
                # 1. まずは「次へ」の文字で探す
                next_button = driver.find_element(By.CSS_SELECTOR, "a[aria-label='次へ']")
            except:
                try:
                    # 2. 見つからない場合、部分一致やクラス名、あるいは「＞」で探す
                    next_button = driver.find_element(By.CSS_SELECTOR, "li.next a, a.next, [title='次へ']")
                except:
                    print("「次へ」ボタンが見つかりません。全ページの処理が完了しました。")
                    break
            
            driver.execute_script("arguments[0].click();", next_button)
            page_count += 1


finally:
    driver.quit()
    print("すべての処理が終了しました。")