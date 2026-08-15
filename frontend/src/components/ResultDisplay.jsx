import React, { useState } from 'react';
import { Copy, Check, CheckCircle2, ArrowRight } from 'lucide-react';

export default function ResultDisplay({ result }) {
  const [copied, setCopied] = useState(false);

  if (!result) return null;

  const { original, corrected } = result;
  const isIdentical = original.trim() === corrected.trim();

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(corrected);
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    } catch (err) {
      console.error('Failed to copy text: ', err);
    }
  };

  return (
    <div className="glass-panel" style={{ animation: 'fadeIn 0.3s ease-in-out' }}>
      <div className="results-header">
        <div className="results-title">
          <CheckCircle2 size={20} color="#10B981" /> Correction Result
        </div>

        <button
          className="btn btn-secondary"
          onClick={handleCopy}
          title="Copy corrected text to clipboard"
        >
          {copied ? (
            <span className="copy-badge">
              <Check size={16} /> Copied!
            </span>
          ) : (
            <>
              <Copy size={16} /> Copy corrected text
            </>
          )}
        </button>
      </div>

      <div className="comparison-box">
        {/* Original Text Card */}
        <div className="comparison-card">
          <div className="card-label original">
            Original Text
          </div>
          <p className="sentence-text">{original}</p>
        </div>

        {/* Corrected Text Card */}
        <div className="comparison-card corrected">
          <div className="card-label corrected">
            <span>Corrected Text</span>
            <span style={{ fontSize: '0.7rem', textTransform: 'none', color: isIdentical ? 'var(--text-muted)' : 'var(--accent-success)' }}>
              {isIdentical ? '✓ No errors detected' : '★ AI Corrected'}
            </span>
          </div>
          <p className="sentence-text">{corrected}</p>
        </div>
      </div>
    </div>
  );
}
