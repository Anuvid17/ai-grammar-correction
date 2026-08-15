from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


MODEL_PATH = Path("models/grammar-t5")

MAX_INPUT_LENGTH = 128
MAX_OUTPUT_LENGTH = 128

NUM_BEAMS = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class GrammarCorrector:

    def __init__(self):

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for this project."
            )

        print("=" * 70)
        print("LOADING GRAMMAR CORRECTION MODEL")
        print("=" * 70)

        print(f"Model: {MODEL_PATH}")
        print(f"Device: {DEVICE}")
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                MODEL_PATH
            )
        )

        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_PATH
            )
        )

        self.model.to(DEVICE)

        self.model.eval()

        self.model.config.use_cache = True

        print("Model loaded successfully.")

        print(
            f"Allocated VRAM: "
            f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
        )

        print("=" * 70)

    def correct(self, text: str) -> str:

        if not text or not text.strip():
            raise ValueError(
                "Input text cannot be empty."
            )

        text = text.strip()

        prompt = "grammar: " + text

        inputs = self.tokenizer(
            prompt,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_length=MAX_OUTPUT_LENGTH,
                num_beams=NUM_BEAMS,
                early_stopping=True
            )

        corrected = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return corrected.strip()


# Singleton model instance
_corrector = None


def get_corrector():

    global _corrector

    if _corrector is None:

        _corrector = GrammarCorrector()

    return _corrector


def correct_text(text: str) -> str:

    corrector = get_corrector()

    return corrector.correct(text)