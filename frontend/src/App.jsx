import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import TextEditor from './components/TextEditor';
import ResultDisplay from './components/ResultDisplay';
import ExamplePicker from './components/ExamplePicker';
import { AlertCircle, RefreshCw } from 'lucide-react';

const DEFAULT_API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

export default function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('checking');
  const [activeApiUrl, setActiveApiUrl] = useState(DEFAULT_API_URL);

  // Health check on load with fallback between 127.0.0.1 and localhost for dev
  const checkHealth = async () => {
    const urlsToTry = [activeApiUrl];
    if (activeApiUrl.includes('127.0.0.1')) {
      urlsToTry.push(activeApiUrl.replace('127.0.0.1', 'localhost'));
    } else if (activeApiUrl.includes('localhost')) {
      urlsToTry.push(activeApiUrl.replace('localhost', '127.0.0.1'));
    }

    for (const url of urlsToTry) {
      try {
        const response = await fetch(`${url}/health`, { method: 'GET' });
        if (response.ok) {
          setActiveApiUrl(url);
          setBackendStatus('online');
          return true;
        }
      } catch (_) {}
    }

    setBackendStatus('offline');
    return false;
  };

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, [activeApiUrl]);

  const handleCorrect = async () => {
    if (!text.trim()) {
      setError('Please enter text to correct.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout

    try {
      const response = await fetch(`${activeApiUrl}/correct`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: text }),
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        let errMessage = `Backend server returned HTTP error ${response.status}.`;
        try {
          const errJson = await response.json();
          if (errJson.detail) {
            errMessage = typeof errJson.detail === 'string' ? errJson.detail : JSON.stringify(errJson.detail);
          }
        } catch (_) {}
        throw new Error(errMessage);
      }

      const data = await response.json();

      if (!data || typeof data.corrected !== 'string') {
        throw new Error('Invalid response structure from backend API.');
      }

      setResult(data);
      setBackendStatus('online');
    } catch (err) {
      clearTimeout(timeoutId);
      if (err.name === 'AbortError') {
        setError('Request timed out. The model inference took too long.');
      } else if (err.message.includes('Failed to fetch') || err.message.includes('NetworkError')) {
        setError('Cannot connect to the backend server. Please check the backend service status.');
        setBackendStatus('offline');
      } else {
        setError(err.message || 'An unexpected error occurred during grammar correction.');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setText('');
    setResult(null);
    setError(null);
  };

  const handleSelectExample = (exampleText) => {
    setText(exampleText);
    setError(null);
  };

  return (
    <div className="container">
      <Header backendStatus={backendStatus} />

      {error && (
        <div className="alert alert-error">
          <AlertCircle size={20} style={{ shrink: 0, marginTop: '2px' }} />
          <div style={{ flex: 1 }}>
            <strong>Correction Error:</strong> {error}
          </div>
          <button
            className="btn btn-ghost"
            style={{ padding: '0.2rem 0.5rem', fontSize: '0.8rem' }}
            onClick={() => setError(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      <TextEditor
        text={text}
        setText={setText}
        onCorrect={handleCorrect}
        onClear={handleClear}
        loading={loading}
      />

      <ResultDisplay result={result} />

      <ExamplePicker
        onSelectExample={handleSelectExample}
        disabled={loading}
      />

      <footer className="footer">
        <p>AI Grammar Correction Model • Fine-tuned Google FLAN-T5-base on 100,000 GEC examples</p>
        <div className="footer-metrics">
          <span className="metric-tag">BLEU: 0.6869</span>
          <span className="metric-tag">GLEU: 0.8311</span>
          <span className="metric-tag">ROUGE-L: 0.8748</span>
          <span className="metric-tag">Exact Match: 0.0886</span>
          <span className="metric-tag">Word Acc: 0.5018</span>
        </div>
      </footer>
    </div>
  );
}
