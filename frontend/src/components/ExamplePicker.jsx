import React from 'react';
import { HelpCircle, ArrowUpRight } from 'lucide-react';

export default function ExamplePicker({ onSelectExample, disabled }) {
  const examples = [
    "She go to school yesterday.",
    "He don't likes playing football.",
    "I has a meeting tomorrow.",
    "They was going to the market.",
    "This are a very good book."
  ];

  return (
    <div className="glass-panel" style={{ padding: '1.25rem' }}>
      <div className="section-heading">
        <HelpCircle size={16} /> Try an example sentence
      </div>

      <div className="examples-grid">
        {examples.map((example, idx) => (
          <button
            key={idx}
            className="example-chip"
            onClick={() => onSelectExample(example)}
            disabled={disabled}
            title="Click to insert example sentence into editor"
          >
            <span>"{example}"</span>
            <ArrowUpRight size={13} style={{ opacity: 0.6, marginLeft: '4px' }} />
          </button>
        ))}
      </div>
    </div>
  );
}
