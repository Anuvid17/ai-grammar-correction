---
title: AI Grammar Correction API
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: FastAPI backend for fine-tuned FLAN-T5 Grammar Error Correction model
---

# AI Grammar Correction API — Hugging Face Docker Space

FastAPI backend service powering the **AI Grammar Correction System**. It serves high-throughput inference for the fine-tuned Seq2Seq transformer model [`anuvid/ai-grammar-correction-model`](https://huggingface.co/anuvid/ai-grammar-correction-model).

---

## 🤖 Model Information
- **Fine-Tuned Model**: [`anuvid/ai-grammar-correction-model`](https://huggingface.co/anuvid/ai-grammar-correction-model)
- **Base Architecture**: `google/flan-t5-base`
- **Task**: Grammatical Error Correction (GEC)
- **Dataset**: 100,000 sentence pairs (80k train / 10k val / 10k test)

---

## 📊 Evaluation Results (Test Set)
- **BLEU**: `0.6869`
- **GLEU**: `0.8311`
- **ROUGE-1**: `0.8819`
- **ROUGE-2**: `0.7698`
- **ROUGE-L**: `0.8748`
- **Exact Match Accuracy**: `0.0886`
- **Word Accuracy**: `0.5018`

---

## 🔌 Endpoints

- **`GET /`**: API status information.
- **`GET /health`**: Health status check.
- **`POST /correct`**: Grammatical error correction endpoint.
