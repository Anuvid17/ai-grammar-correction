# AI Grammar Correction System

An end-to-end Grammatical Error Correction (GEC) application powered by a fine-tuned **Google FLAN-T5-base** sequence-to-sequence transformer model, served via an asynchronous **FastAPI** backend service, and deployed to **Vercel** with a modern **React + Vite** web interface.

---

## 📌 Project Overview & Architecture

```
                               ┌─────────────────────────────┐
                               │       Vercel Frontend       │
                               │   (React 18 + Vite SPA)     │
                               └──────────────┬──────────────┘
                                              │
                                              │ HTTPS POST /correct
                                              ▼
                               ┌─────────────────────────────┐
                               │   FastAPI Backend Service   │
                               │   (Render / Cloud Server)   │
                               └──────────────┬──────────────┘
                                              │
                                              │ PyTorch Inference
                                              ▼
                               ┌─────────────────────────────┐
                               │   Fine-Tuned FLAN-T5-base   │
                               │   (models/grammar-t5)       │
                               └─────────────────────────────┘
```

---

## 🤖 ML Model & Dataset

### Dataset Specifications
- **Total Sentence Pairs**: 100,000
- **Train Set**: 80,000 pairs (80%)
- **Validation Set**: 10,000 pairs (10%)
- **Test Set**: 10,000 pairs (10%)

### Evaluation Results (Unseen Test Set)
- **BLEU**: `0.6869`
- **GLEU**: `0.8311`
- **ROUGE-1**: `0.8819`
- **ROUGE-2**: `0.7698`
- **ROUGE-L**: `0.8748`
- **Exact Match Accuracy**: `0.0886`
- **Word Accuracy**: `0.5018`

---

## 🔌 Backend API Endpoints

- **`GET /`**: Server information and status.
- **`GET /health`**: Health status (`{"status": "healthy", "model_loaded": true}`).
- **`POST /correct`**: Grammatical error correction endpoint. Accepts `{"text": "..."}` and returns `{"original": "...", "corrected": "..."}`.

---

## 🛠️ Local Development

### 1. One-Command Launch
Start both FastAPI backend and React frontend dev servers simultaneously:
```bash
python start.py
```

### 2. Manual Commands
- **Backend**: `python -m uvicorn src.api:app --host 127.0.0.1 --port 8000`
- **Frontend**: `cd frontend && npm install && npm run dev`

---

## ☁️ Deployment Instructions

### Frontend (Vercel)
1. Import repository `Anuvid17/ai-grammar-correction` into Vercel Dashboard.
2. Set **Root Directory**: `frontend`.
3. Set **Framework Preset**: `Vite`.
4. Set **Build Command**: `npm run build`.
5. Set **Output Directory**: `dist`.
6. Add Environment Variable:
   - `VITE_API_URL`: `<YOUR_DEPLOYED_FASTAPI_BACKEND_URL>`

### Backend (FastAPI Web Service)
1. Deploy as a Web Service on Render / Railway / AWS.
2. Build Command: `pip install -r requirements-prod.txt`.
3. Start Command: `uvicorn src.api:app --host 0.0.0.0 --port $PORT`.
4. Add Environment Variable:
   - `ALLOWED_ORIGINS`: `<YOUR_VERCEL_FRONTEND_URL>`

---

## 📁 Project Structure

```
ai-grammar-correction/
│
├── frontend/                     # React + Vite Frontend App (Vercel Deployment)
│   ├── src/                      # React UI Components, App.jsx, index.css
│   ├── package.json              # Frontend dependencies
│   ├── vite.config.js            # Vite configuration
│   ├── vercel.json               # Vercel SPA rewrite rules
│   └── .env.example              # Environment variables template
│
├── src/                          # Machine Learning & Backend Source Code
│   ├── api.py                    # FastAPI application & CORS configuration
│   ├── corrector.py              # GrammarCorrector class with FLAN-T5 model
│   ├── config.py                 # Paths & model configuration
│   ├── train.py                  # Model fine-tuning script
│   └── test_inference.py         # Inference test script
│
├── models/
│   └── grammar-t5/               # Fine-tuned FLAN-T5 config and tokenizers
│
├── render.yaml                   # Backend Render deployment blueprint
├── requirements-prod.txt         # Production Python dependencies
├── requirements.txt              # Primary requirements manifest
├── start.py                      # One-command dual server launcher
└── README.md                     # Project documentation
```
