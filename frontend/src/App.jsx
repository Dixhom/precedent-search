import React, { useState, useEffect } from 'react';
import { Scale, Search, BookOpen, FileText, Cpu } from 'lucide-react';
import legalImage from './assets/legal.png';

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

function App() {
  const [keyword, setKeyword] = useState('');
  const [model, setModel] = useState('ruri-large');
  const [precedents, setPrecedents] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [viewerTitle, setViewerTitle] = useState('');
  const [viewerContent, setViewerContent] = useState('');
  const [isSearching, setIsSearching] = useState(false);
  const [isLoadingContent, setIsLoadingContent] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);

  // Fetch all precedents on startup
  useEffect(() => {
    fetch(`${API_BASE}/precedents`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load precedents');
        return res.json();
      })
      .then((data) => {
        setPrecedents(data);
        setInitialLoading(false);
      })
      .catch((err) => {
        console.error(err);
        alert('判例データの取得に失敗しました。');
        setInitialLoading(false);
      });
  }, []);

  const handleSearch = (e) => {
    e.preventDefault();
    if (!keyword.trim()) {
      alert('キーワードを入力してください。');
      return;
    }

    setIsSearching(true);
    fetch(`${API_BASE}/search`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        query: keyword,
        model: model,
      }),
    })
      .then((res) => {
        if (!res.ok) throw new Error('Search failed');
        return res.json();
      })
      .then((data) => {
        setPrecedents(data);
        setIsSearching(false);
      })
      .catch((err) => {
        console.error(err);
        alert('検索中にエラーが発生しました。');
        setIsSearching(false);
      });
  };

  const handleRowDoubleClick = (id) => {
    setSelectedId(id);
    setIsLoadingContent(true);
    setViewerContent('');

    fetch(`${API_BASE}/precedents/${id}/content`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load content');
        return res.json();
      })
      .then((data) => {
        setViewerTitle(data.title);
        setViewerContent(data.content);
        setIsLoadingContent(false);
      })
      .catch((err) => {
        console.error(err);
        alert('判例本文の読み込みに失敗しました。');
        setIsLoadingContent(false);
      });
  };

  return (
    <div>
      {/* Jumbotron Header */}
      <header className="jumbotron" style={{ backgroundImage: `linear-gradient(rgba(8, 12, 20, 0.8), rgba(8, 12, 20, 0.95)), url(${legalImage})` }}>
        <div className="title-container">
          <Scale className="title-icon" size={48} />
          <h1 className="app-title">Legal Search</h1>
          <p className="app-subtitle">AI搭載・過去判例類似度検索システム</p>
        </div>

        {/* Search Panel Card */}
        <div className={`search-card ${isSearching ? 'grayed-out' : ''}`}>
          <form onSubmit={handleSearch} className="search-form">
            <div className="input-group">
              <label htmlFor="keyword" className="input-label">
                <Search size={16} />
                検索キーワード
              </label>
              <input
                id="keyword"
                type="text"
                className="search-input"
                placeholder="例: 強制執行における第三者異議の訴え"
                value={keyword}
                onChange={(e) => setKeyword(e.target.value)}
                disabled={isSearching}
              />
            </div>

            <div className="select-group">
              <label htmlFor="model" className="input-label">
                <Cpu size={16} />
                埋め込みモデル
              </label>
              <select
                id="model"
                className="model-select"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={isSearching}
              >
                <option value="ruri-large">ruri-large (日本語特化)</option>
              </select>
            </div>

            <button
              type="submit"
              className="search-button"
              disabled={isSearching}
            >
              <Search size={18} />
              検索を実行
            </button>
          </form>
        </div>
      </header>

      {/* Main Body Layout */}
      <main className="app-container">
        {/* Left Side: Precedent List View */}
        <section className="panel" style={{ position: 'relative' }}>
          <div className="panel-header">
            <h2 className="panel-title">
              <BookOpen size={20} />
              判例検索結果一覧
            </h2>
            <span className="panel-count">
              {precedents.length} 件
            </span>
          </div>

          <div className="table-wrapper">
            {isSearching && (
              <div className="search-loading-overlay">
                <div className="spinner"></div>
                <div className="loading-text">類似度スコア算出中...</div>
              </div>
            )}
            
            {initialLoading ? (
              <div className="viewer-placeholder">
                <div className="spinner"></div>
                <div className="placeholder-text">判例データベース読込中...</div>
              </div>
            ) : (
              <table className="precedent-table">
                <thead>
                  <tr>
                    <th>判例名 (クリックで表示)</th>
                    <th style={{ textAlign: 'right' }}>類似度スコア</th>
                  </tr>
                </thead>
                <tbody>
                  {precedents.map((item) => (
                    <tr
                      key={item.id}
                      className={`precedent-row ${selectedId === item.id ? 'selected' : ''}`}
                      onClick={() => handleRowDoubleClick(item.id)}
                    >
                      <td className="cell-title">{item.title}</td>
                      <td className="cell-score">
                        {item.score !== undefined && item.score !== null
                          ? item.score.toFixed(4)
                          : '0.0000'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>

        {/* Right Side: Precedent Document Viewer */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              <FileText size={20} />
              判例本文ビューアー
            </h2>
            {viewerTitle && (
              <span className="panel-count" style={{ maxWidth: '300px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {viewerTitle}
              </span>
            )}
          </div>

          <div className="text-viewer-body">
            {isLoadingContent ? (
              <div className="viewer-placeholder">
                <div className="spinner"></div>
                <div className="placeholder-text">本文データを読み込んでいます...</div>
              </div>
            ) : viewerContent ? (
              <div className="precedent-content">
                {viewerContent}
              </div>
            ) : (
              <div className="viewer-placeholder">
                <Scale className="placeholder-icon" size={64} />
                <p className="placeholder-text">
                  左のリストから判例をクリックして、<br />
                  ここに判例の全文を表示します。
                </p>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
