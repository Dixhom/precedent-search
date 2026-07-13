# Legal Search

過去の判例をキーワードや文章表現で埋め込みベクトル検索できるサービスです。法曹界関係者向けに利益があります。

# 前準備

1. `python data/scrape.py`を実行します。判例データのスクレイピングが実施されます。同時にpdfplumberによりダウンロードしたpdfがテキストに変換されます。元のpdfは削除されます。
2. `python data/format.py`を実行します。判例のテキストデータが整形されます。
3. `python data/embedding.py`, `python data/embedding-ruri.py`を実行します。判例データの埋め込みベクトルが計算されます。

# dataフォルダのその他のファイル

- antigravity_prompt.md: antigravityに指示してウェブアプリを生成したときのプロンプト
- search.py: 前準備をした後、埋め込みベクトルによる手動検索を実施したときのファイル
- three_models_search_query_result.txt: search.pyで3つのモデルにより検索をしたときの結果

# アプリの使い方

1. 検索キーワードを入力します
2. 埋め込みモデルを選択します
3. 検索を実行します
4. 判例検索結果一覧に類似度スコアの降順に検索結果が出ます
5. 結果の一つをクリックして、判例本文ビューアーに表示させます

# ローカルでの使い方

1. `cd backend`
2. `python -m venv .venv`
3. `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `uvicorn main:app --reload` (バックエンドのサーバーを起動する)
6. ターミナルをもう一つ起動する
6. `cd ../frontend`
7. `npm install`
8. `npm run dev`

# サーバーに配置するファイル群

`app/`にあります。