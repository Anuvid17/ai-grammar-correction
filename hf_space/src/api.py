import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.corrector import GrammarCorrector


app = FastAPI(
    title="AI Grammar Correction API",
    description="Fine-tuned FLAN-T5 Grammar Correction System",
    version="1.0.0"
)

# Configure CORS origins
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://*.hf.space",
    "*"
]

env_origins = os.environ.get("ALLOWED_ORIGINS")
if env_origins:
    origins = [o.strip() for o in env_origins.split(",") if o.strip()]
    for default_origin in default_origins:
        if default_origin not in origins:
            origins.append(default_origin)
else:
    origins = default_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


corrector = GrammarCorrector()


class CorrectionRequest(BaseModel):
    text: str


class CorrectionResponse(BaseModel):
    original: str
    corrected: str


HTML_INTERFACE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Grammar Correction System</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-card: #1e293b;
            --bg-input: #334155;
            --accent: #6366f1;
            --accent-hover: #4f46e5;
            --accent-glow: rgba(99, 102, 241, 0.25);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --success: #10b981;
            --border: #475569;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        body {
            background-color: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 2rem 1rem;
        }

        .container {
            max-width: 800px;
            width: 100%;
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        .badge {
            display: inline-block;
            background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            color: white;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 14px var(--accent-glow);
        }

        h1 {
            font-size: 2.25rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            margin-bottom: 0.5rem;
            background: linear-gradient(to right, #ffffff, #cbd5e1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        header p {
            color: var(--text-secondary);
            font-size: 1rem;
        }

        .card {
            background-color: var(--bg-card);
            border-radius: 1rem;
            padding: 2rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3), 0 10px 10px -5px rgba(0, 0, 0, 0.2);
            margin-bottom: 2rem;
        }

        .form-group {
            margin-bottom: 1.5rem;
        }

        label {
            display: block;
            font-size: 0.875rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        textarea {
            width: 100%;
            height: 120px;
            background-color: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: 0.75rem;
            padding: 1rem;
            color: var(--text-primary);
            font-size: 1rem;
            resize: vertical;
            outline: none;
            transition: all 0.2s ease;
        }

        textarea:focus {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px var(--accent-glow);
        }

        .sample-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.75rem;
        }

        .chip {
            background-color: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: var(--text-secondary);
            padding: 0.4rem 0.8rem;
            border-radius: 0.5rem;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .chip:hover {
            background-color: rgba(99, 102, 241, 0.15);
            border-color: var(--accent);
            color: var(--text-primary);
        }

        .btn-primary {
            width: 100%;
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            color: white;
            border: none;
            padding: 0.9rem;
            font-size: 1rem;
            font-weight: 600;
            border-radius: 0.75rem;
            cursor: pointer;
            transition: all 0.2s ease;
            box-shadow: 0 4px 14px var(--accent-glow);
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.5rem;
        }

        .btn-primary:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px var(--accent-glow);
        }

        .btn-primary:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .result-box {
            display: none;
            margin-top: 1.5rem;
            padding: 1.25rem;
            border-radius: 0.75rem;
            background-color: rgba(16, 185, 129, 0.1);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }

        .result-box.active {
            display: block;
        }

        .result-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--success);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }

        .result-text {
            font-size: 1.1rem;
            font-weight: 500;
            color: var(--text-primary);
            line-height: 1.5;
        }

        .spinner {
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255, 255, 255, 0.3);
            border-radius: 50%;
            border-top-color: white;
            animation: spin 0.8s linear infinite;
            display: none;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        footer {
            margin-top: auto;
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.85rem;
        }

        footer a {
            color: var(--accent);
            text-decoration: none;
        }

        footer a:hover {
            text-decoration: underline;
        }

        .api-links {
            display: flex;
            justify-content: center;
            gap: 1.5rem;
            margin-top: 0.5rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <span class="badge">Fine-Tuned FLAN-T5 Model</span>
            <h1>AI Grammar Correction</h1>
            <p>High-precision grammatical error correction powered by PyTorch & Transformers</p>
        </header>

        <div class="card">
            <div class="form-group">
                <label for="inputText">Enter Text to Correct</label>
                <textarea id="inputText" placeholder="e.g. She go to college every day and I has an apple..."></textarea>
                
                <div class="sample-chips">
                    <span class="chip" onclick="setSample('She go to college every day.')">"She go to college every day."</span>
                    <span class="chip" onclick="setSample('He have a beautiful car.')">"He have a beautiful car."</span>
                    <span class="chip" onclick="setSample('Yesterday I go to market and buyed apples.')">"Yesterday I go to market and buyed apples."</span>
                </div>
            </div>

            <button class="btn-primary" id="correctBtn" onclick="correctGrammar()">
                <div class="spinner" id="spinner"></div>
                <span id="btnText">✨ Correct Grammar</span>
            </button>

            <div class="result-box" id="resultBox">
                <div class="result-title">Corrected Result</div>
                <div class="result-text" id="resultText"></div>
            </div>
        </div>

        <footer>
            <p>Model ID: <strong>anuvid/ai-grammar-correction-model</strong></p>
            <div class="api-links">
                <a href="/docs" target="_blank">📄 Swagger API Docs</a>
                <a href="/health" target="_blank">💚 Health Check</a>
                <a href="https://huggingface.co/anuvid/ai-grammar-correction-model" target="_blank">🤗 Hugging Face Model</a>
            </div>
        </footer>
    </div>

    <script>
        function setSample(text) {
            document.getElementById('inputText').value = text;
        }

        async function correctGrammar() {
            const input = document.getElementById('inputText').value.trim();
            if (!input) return;

            const btn = document.getElementById('correctBtn');
            const spinner = document.getElementById('spinner');
            const btnText = document.getElementById('btnText');
            const resultBox = document.getElementById('resultBox');
            const resultText = document.getElementById('resultText');

            btn.disabled = true;
            spinner.style.display = 'block';
            btnText.innerText = 'Processing...';
            resultBox.classList.remove('active');

            try {
                const response = await fetch('/correct', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: input })
                });
                const data = await response.json();
                
                resultText.innerText = data.corrected || data.original;
                resultBox.classList.add('active');
            } catch (err) {
                console.error(err);
                alert('Error processing grammar correction. Please try again.');
            } finally {
                btn.disabled = false;
                spinner.style.display = 'none';
                btnText.innerText = '✨ Correct Grammar';
            }
        }
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_INTERFACE


@app.get("/info")
def info():
    return {
        "project": "AI Grammar Correction",
        "model": "Fine-tuned FLAN-T5-base",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post(
    "/correct",
    response_model=CorrectionResponse
)
def correct(
    request: CorrectionRequest
):
    corrected = corrector.correct(
        request.text
    )

    return {
        "original": request.text,
        "corrected": corrected
    }