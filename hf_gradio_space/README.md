---
title: AI Grammar Correction System
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.19.2
app_file: app.py
pinned: true
license: apache-2.0
short_description: FLAN-T5 powered Grammatical Error Correction System
---

# AI Grammar Correction System 📝

An end-to-end Grammatical Error Correction (GEC) application powered by a fine-tuned **Google FLAN-T5-base** sequence-to-sequence transformer model ([`anuvid/ai-grammar-correction-model`](https://huggingface.co/anuvid/ai-grammar-correction-model)).

---

## 🤖 Model Information
- **Model**: [`anuvid/ai-grammar-correction-model`](https://huggingface.co/anuvid/ai-grammar-correction-model)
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
