import React from 'react';
import { Sparkles, Trash2, FileText, Type } from 'lucide-react';

export default function TextEditor({
  text,
  setText,
  onCorrect,
  onClear,
  loading,
}) {
  const charCount = text.length;
  const wordCount = text.trim() === '' ? 0 : text.trim().split(/\s+/).length;

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!loading && text.trim()) {
      onCorrect();
    }
  };

  const handleKeyDown = (e) => {
    // Ctrl+Enter or Cmd+Enter to trigger correction
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      if (!loading && text.trim()) {
        onCorrect();
      }
    }
  };

  return (
    <div className="glass-panel">
      <form onSubmit={handleSubmit}>
        <div className="editor-container">
          <textarea
            className="editor-textarea"
            placeholder="Type or paste your text here (e.g. She go to school yesterday)..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={5}
            disabled={loading}
          />
        </div>

        <div className="editor-footer">
          <div className="editor-stats">
            <span className="stat-item" title="Word Count">
              <FileText size={15} /> Word count: <strong>{wordCount}</strong>
            </span>
            <span className="stat-item" title="Character Count">
              <Type size={15} /> Characters: <strong>{charCount}</strong>
            </span>
          </div>

          <div className="action-group">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={onClear}
              disabled={loading || (!text && charCount === 0)}
              title="Clear input and results"
            >
              <Trash2 size={16} /> Clear
            </button>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || !text.trim()}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Analyzing grammar...
                </>
              ) : (
                <>
                  <Sparkles size={18} /> Correct Grammar
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
