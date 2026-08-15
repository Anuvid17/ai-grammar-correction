import React from 'react';
import { Sparkles } from 'lucide-react';
import StatusBadge from './StatusBadge';

export default function Header({ backendStatus }) {
  return (
    <header className="header">
      <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '1rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
        <div className="header-badge">
          <Sparkles size={14} /> Fine-Tuned FLAN-T5 Model
        </div>
        <StatusBadge status={backendStatus} />
      </div>

      <h1 className="header-title">AI Grammar Correction</h1>
      <p className="header-subtitle">
        AI-powered grammatical error correction using a fine-tuned FLAN-T5 transformer model.
      </p>
    </header>
  );
}
