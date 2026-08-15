# AI Grammar Correction System

An end-to-end production-ready Grammatical Error Correction (GEC) application powered by a fine-tuned **Google FLAN-T5-base** sequence-to-sequence transformer model, served via an asynchronous **FastAPI** backend, and rendered with a modern **React + Vite** web interface.

---

## 📌 Project Overview & Problem Statement

Grammatical errors in written communication can impede clarity, professional communication, and language learning. Traditional rule-based grammar checkers often fail to catch complex context-dependent errors. 

The **AI Grammar Correction System** leverages deep learning to automatically detect and correct grammatical, syntactical, and stylistic errors in English sentences, outputting natural and fluent corrections in real-time.

---

## 🎯 Objectives

1. **High-Accuracy Correction**: Fine-tune a Seq2Seq transformer model to handle complex grammatical errors (subject-verb agreement, verb tense, preposition usage, word order).
2. **Low-Latency REST API**: Build an asynchronous FastAPI backend for high-throughput inference on CPU/GPU.
3. **Interactive User Interface**: Deliver a modern glassmorphic React interface with side-by-side text comparisons, live health monitoring, and one-click example pickers.
4. **Cloud Production Readiness**: Containerize and deploy seamless backend and frontend services using Render Blueprints.

---

## 🏗️ System Architecture

```
                               ┌─────────────────────────────┐
                               │    React + Vite Frontend    │
                               │  (ai-grammar-correction-ui) │
                               └──────────────┬──────────────┘
                                              │
                                              │ HTTPS POST /correct
                                              ▼
                               ┌─────────────────────────────┐
                               │       FastAPI Backend       │
                               │ (ai-grammar-correction-api) │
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
- **Source**: Curated Grammatical Error Correction Dataset
- **Total Sentence Pairs**: 100,000
- **Train Set**: 80,000 pairs (80%)
- **Validation Set**: 10,000 pairs (10%)
- **Test Set**: 10,000 pairs (10%)

### Model Configuration
- **Base Model**: `google/flan-t5-base`
- **Fine-Tuned Model Weights**: Stored in `models/grammar-t5/`
- **Prefix Prompt**: `"grammar: <input_text>"`
- **Max Sequence Length**: 128 tokens
- **Inference Decoding**: Beam search (4 beams), early stopping, 3-gram repeat prevention

---

## 📊 Evaluation Results

Evaluated on the 10,000 unseen test set examples:

| Evaluation Metric | Test Score |
| :--- | :--- |
| **BLEU** | `0.6869` |
| **GLEU** | `0.8311` |
| **ROUGE-1** | `0.8819` |
| **ROUGE-2** | `0.7698` |
| **ROUGE-L** | `0.8748` |
| **Exact Match Accuracy** | `0.0886` |
| **Word Accuracy** | `0.5018` |

---

## 🔌 API Endpoints

### 1. Root Information
- **Endpoint**: `GET /`
- **Response**: `{"project": "AI Grammar Correction", "model": "Fine-tuned FLAN-T5-base", "status": "running"}`

### 2. Health Check
- **Endpoint**: `GET /health`
- **Response**: `{"status": "healthy", "model_loaded": true}`

### 3. Grammar Correction
- **Endpoint**: `POST /correct`
- **Request Body**:
  ```json
  {
    "text": "She go to school yesterday."
  }
  ```
- **Response**:
  ```json
  {
    "original": "She go to school yesterday.",
    "corrected": "She went to school yesterday."
  }
  ```

---

## 🛠️ Local Installation & Setup

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm

### Step-by-Step Installation

1. **Clone Repository**:
   ```bash
   git clone https://github.com/Anuvid17/ai-grammar-correction.git
   cd ai-grammar-correction
   ```

2. **Set Up Python Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements-prod.txt
   cd frontend
   npm install
   cd ..
   ```

---

## 🚀 One-Command Local Startup

Start both backend and frontend servers simultaneously using the unified launcher:

```bash
python start.py
```

- **Frontend Interface**: [http://localhost:5173](http://localhost:5173)
- **FastAPI API**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Swagger Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

*Press `Ctrl+C` in the terminal to stop all running processes cleanly.*

---

## ☁️ Production Deployment (Render)

This repository is pre-configured for automated deployment using Render Blueprints (`render.yaml`).

### Deployment Steps:
1. Push code to GitHub repository: `Anuvid17/ai-grammar-correction`.
2. In [Render Dashboard](https://dashboard.render.com), click **New +** $\rightarrow$ **Blueprint**.
3. Select your repository `Anuvid17/ai-grammar-correction`.
4. Render will automatically create both:
   - **FastAPI Web Service**: `ai-grammar-correction-api`
   - **React Static Site**: `ai-grammar-correction-ui`

---

## 📁 Project Structure

```
ai-grammar-correction/
│
├── frontend/                     # React + Vite Frontend Application
│   ├── src/                      # UI Components, App.jsx, index.css
│   ├── package.json              # React dependencies
│   ├── vite.config.js            # Vite configuration
│   └── .env.example              # Environment variables template
│
├── src/                          # Machine Learning & Backend Source Code
│   ├── api.py                    # FastAPI application & CORS configuration
│   ├── corrector.py              # GrammarCorrector class with FLAN-T5 model
│   ├── config.py                 # Cross-platform path & hyperparameter settings
│   ├── train.py                  # Model training pipeline
│   ├── evaluate.py               # Test-set evaluation pipeline
│   └── test_inference.py         # Standalone inference verification script
│
├── models/
│   └── grammar-t5/               # Fine-tuned FLAN-T5 weights and tokenizers
│
├── .gitattributes                # Git LFS configuration for model binaries
├── .gitignore                    # Version control exclusion rules
├── .python-version               # Python version pinning (3.11)
├── render.yaml                   # Render deployment blueprint
├── requirements-prod.txt         # Production CPU requirements
├── requirements.txt              # Primary requirements manifest
├── start.py                      # One-command dual server launcher
└── README.md                     # Project documentation
```

---

## 🧰 Technologies Used

- **Machine Learning**: PyTorch, Hugging Face Transformers, SentencePiece, Datasets, Evaluate
- **Backend API**: FastAPI, Uvicorn, Pydantic, Python-Multipart
- **Frontend UI**: React 18, Vite, Lucide Icons, CSS Glassmorphism
- **Deployment & Infra**: Render, Git LFS, GitHub

---

## ⚠️ Limitations & Future Improvements

### Current Limitations
- **CPU Inference Delay**: On free cloud tiers without GPU acceleration, model inference can take 2–5 seconds per sentence.
- **Max Input Length**: Fixed at 128 tokens per request for optimal memory bounds.

### Future Enhancements
- **Paragraph-Level Correction**: Implement sliding window tokenization to process full essays/documents.
- **Error Classification**: Highlight specific error types (e.g., spelling, grammar, punctuation) using token diffing.
- **ONNX / TensorRT Export**: Quantize model weights for 4x faster CPU inference.
