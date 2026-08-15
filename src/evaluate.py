# src/evaluate.py

import os
import re
import math
import time
import json
from pathlib import Path

import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset

# CONFIGURATION

MODEL_PATH = Path("models/grammar-t5")

TEST_FILE = Path(
    "data/processed/large_gec/test.csv"
)

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = OUTPUT_DIR / "test_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "evaluation_metrics.json"

MODEL_NAME = "google/flan-t5-base"

MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

# RTX 5050 8 GB
BATCH_SIZE = 8

NUM_BEAMS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# GPU CHECK

def check_gpu():

    print("=" * 70)
    print("GPU CONFIGURATION")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. "
            "This project is configured for GPU-only evaluation."
        )

    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    total_memory = torch.cuda.get_device_properties(0).total_memory
    print(
        f"VRAM: {total_memory / 1024**3:.2f} GB"
    )

    print(f"Using device: {DEVICE}")

    torch.cuda.empty_cache()

    print(
        f"Initial allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    print()


# LOAD TEST DATA

def load_test_data():

    print("=" * 70)
    print("LOADING TEST DATASET")
    print("=" * 70)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found:\n{TEST_FILE}"
        )

    dataset = load_dataset(
        "csv",
        data_files={
            "test": str(TEST_FILE)
        }
    )["test"]

    print(f"Test examples: {len(dataset)}")

    print("\nExample:")
    print(f"INPUT : {dataset[0]['input']}")
    print(f"TARGET: {dataset[0]['target']}")

    print()

    return dataset


# LOAD MODEL

def load_model():

    print("=" * 70)
    print("LOADING FINE-TUNED MODEL")
    print("=" * 70)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found:\n{MODEL_PATH}"
        )

    print(f"Model path: {MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH
    )

    model.to(DEVICE)

    model.eval()

    # Important for T5 + inference
    model.config.use_cache = True

    print(f"Model: {MODEL_PATH}")
    print(f"Device: {next(model.parameters()).device}")

    print(
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    print(
        f"Reserved: "
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
    )

    print()

    return tokenizer, model


# TEXT NORMALIZATION

def normalize_text(text):

    text = str(text)

    text = text.strip()

    text = re.sub(r"\s+", " ", text)

    return text.lower()


# METRIC IMPLEMENTATIONS

def simple_bleu(references, predictions):

    """
    Lightweight corpus BLEU implementation.

    Uses 1-4 gram precision with brevity penalty.
    """

    clipped_counts = [0, 0, 0, 0]
    total_counts = [0, 0, 0, 0]

    prediction_length = 0
    reference_length = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        ref_tokens = normalize_text(reference).split()
        pred_tokens = normalize_text(prediction).split()

        prediction_length += len(pred_tokens)

        # closest reference length
        reference_length += len(ref_tokens)

        for n in range(1, 5):

            ref_ngrams = {}

            for i in range(len(ref_tokens) - n + 1):

                gram = tuple(
                    ref_tokens[i:i+n]
                )

                ref_ngrams[gram] = (
                    ref_ngrams.get(gram, 0) + 1
                )

            pred_ngrams = {}

            for i in range(len(pred_tokens) - n + 1):

                gram = tuple(
                    pred_tokens[i:i+n]
                )

                pred_ngrams[gram] = (
                    pred_ngrams.get(gram, 0) + 1
                )

            for gram, count in pred_ngrams.items():

                clipped_counts[n-1] += min(
                    count,
                    ref_ngrams.get(gram, 0)
                )

            total_counts[n-1] += max(
                len(pred_tokens) - n + 1,
                0
            )

    precisions = []

    for clipped, total in zip(
        clipped_counts,
        total_counts
    ):

        if total == 0:
            precisions.append(0.0)

        else:
            precisions.append(
                clipped / total
            )

    if prediction_length == 0:
        return 0.0

    if prediction_length < reference_length:

        brevity_penalty = math.exp(
            1 - reference_length / prediction_length
        )

    else:

        brevity_penalty = 1.0

    if any(p == 0 for p in precisions):

        return 0.0

    geometric_mean = math.exp(
        sum(
            math.log(p)
            for p in precisions
        ) / 4
    )

    return brevity_penalty * geometric_mean


def exact_match_accuracy(
    references,
    predictions
):

    matches = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        if normalize_text(reference) == normalize_text(
            prediction
        ):

            matches += 1

    return matches / len(references)


def word_accuracy(
    references,
    predictions
):

    total_correct = 0
    total_words = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        ref_words = normalize_text(
            reference
        ).split()

        pred_words = normalize_text(
            prediction
        ).split()

        for ref_word, pred_word in zip(
            ref_words,
            pred_words
        ):

            if ref_word == pred_word:
                total_correct += 1

        total_words += len(ref_words)

    if total_words == 0:
        return 0.0

    return total_correct / total_words


def corpus_gleu(
    references,
    predictions
):

    total_score = 0.0

    count = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        ref_tokens = normalize_text(
            reference
        ).split()

        pred_tokens = normalize_text(
            prediction
        ).split()

        if not pred_tokens:
            continue

        ref_set = set(ref_tokens)
        pred_set = set(pred_tokens)

        if not ref_set or not pred_set:
            continue

        overlap = len(
            ref_set.intersection(pred_set)
        )

        precision = overlap / len(
            pred_set
        )

        recall = overlap / len(
            ref_set
        )

        if precision + recall == 0:
            score = 0.0

        else:
            score = (
                2 * precision * recall
                / (precision + recall)
            )

        total_score += score

        count += 1

    if count == 0:
        return 0.0

    return total_score / count


# OPTIONAL ROUGE

def calculate_rouge(
    references,
    predictions
):

    try:

        from rouge_score import rouge_scorer

    except ImportError:

        print(
            "rouge-score not installed."
        )

        print(
            "Install with:"
        )

        print(
            "pip install rouge-score"
        )

        return None

    scorer = rouge_scorer.RougeScorer(
        [
            "rouge1",
            "rouge2",
            "rougeL"
        ],
        use_stemmer=True
    )

    totals = {
        "rouge1": 0.0,
        "rouge2": 0.0,
        "rougeL": 0.0
    }

    for reference, prediction in zip(
        references,
        predictions
    ):

        scores = scorer.score(
            reference,
            prediction
        )

        totals["rouge1"] += scores[
            "rouge1"
        ].fmeasure

        totals["rouge2"] += scores[
            "rouge2"
        ].fmeasure

        totals["rougeL"] += scores[
            "rougeL"
        ].fmeasure

    n = len(references)

    return {
        key: value / n
        for key, value in totals.items()
    }


# GENERATE PREDICTIONS

def generate_predictions(
    dataset,
    tokenizer,
    model
):

    print("=" * 70)
    print("GENERATING TEST PREDICTIONS")
    print("=" * 70)

    inputs = dataset["input"]

    references = dataset["target"]

    predictions = []

    total = len(inputs)

    start_time = time.time()

    for start in range(
        0,
        total,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            total
        )

        batch_inputs = inputs[
            start:end
        ]

        # Prefix used during training
        batch_inputs = [
            "grammar: " + text
            for text in batch_inputs
        ]

        encoded = tokenizer(
            batch_inputs,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.inference_mode():

            outputs = model.generate(
                **encoded,
                max_length=MAX_TARGET_LENGTH,
                num_beams=NUM_BEAMS,
                early_stopping=True
            )

        batch_predictions = tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )

        predictions.extend(
            batch_predictions
        )

        if (
            (end % 500 == 0)
            or end == total
        ):

            elapsed = time.time() - start_time

            speed = end / elapsed

            remaining = (
                total - end
            ) / speed

            print(
                f"{end:,}/{total:,} | "
                f"{speed:.2f} samples/sec | "
                f"ETA: {remaining / 60:.1f} min"
            )

    print()

    return references, predictions


# SAVE PREDICTIONS

def save_predictions(
    inputs,
    references,
    predictions
):

    print("=" * 70)
    print("SAVING PREDICTIONS")
    print("=" * 70)

    df = pd.DataFrame(
        {
            "input": inputs,
            "target": references,
            "prediction": predictions
        }
    )

    df.to_csv(
        PREDICTIONS_FILE,
        index=False,
        encoding="utf-8"
    )

    print(
        f"Saved to:\n{PREDICTIONS_FILE}"
    )

    print()


# CALCULATE METRICS

def calculate_metrics(
    references,
    predictions
):

    print("=" * 70)
    print("CALCULATING METRICS")
    print("=" * 70)

    bleu = simple_bleu(
        references,
        predictions
    )

    gleu = corpus_gleu(
        references,
        predictions
    )

    exact_match = exact_match_accuracy(
        references,
        predictions
    )

    word_acc = word_accuracy(
        references,
        predictions
    )

    rouge = calculate_rouge(
        references,
        predictions
    )

    metrics = {

        "test_examples": len(
            references
        ),

        "bleu": bleu,

        "gleu": gleu,

        "exact_match_accuracy":
            exact_match,

        "word_accuracy":
            word_acc
    }

    if rouge is not None:

        metrics.update(rouge)

    print()

    print(
        f"BLEU:                 {bleu:.4f}"
    )

    print(
        f"GLEU:                 {gleu:.4f}"
    )

    print(
        f"Exact Match Accuracy: {exact_match:.4f}"
    )

    print(
        f"Word Accuracy:        {word_acc:.4f}"
    )

    if rouge:

        print(
            f"ROUGE-1:              "
            f"{rouge['rouge1']:.4f}"
        )

        print(
            f"ROUGE-2:              "
            f"{rouge['rouge2']:.4f}"
        )

        print(
            f"ROUGE-L:              "
            f"{rouge['rougeL']:.4f}"
        )

    print()

    return metrics


# SAVE METRICS

def save_metrics(metrics):

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print(
        f"Metrics saved to:\n{METRICS_FILE}"
    )


# SHOW EXAMPLES

def show_examples(
    inputs,
    references,
    predictions,
    count=10
):

    print("=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)

    for i in range(
        min(count, len(inputs))
    ):

        print(
            f"\nExample {i + 1}"
        )

        print(
            f"INPUT:\n{inputs[i]}"
        )

        print(
            f"EXPECTED:\n{references[i]}"
        )

        print(
            f"PREDICTED:\n{predictions[i]}"
        )

        print("-" * 70)


# MAIN

def main():

    check_gpu()

    dataset = load_test_data()

    tokenizer, model = load_model()

    references, predictions = generate_predictions(
        dataset,
        tokenizer,
        model
    )

    save_predictions(
        dataset["input"],
        references,
        predictions
    )

    metrics = calculate_metrics(
        references,
        predictions
    )

    save_metrics(metrics)

    show_examples(
        dataset["input"],
        references,
        predictions,
        count=10
    )

    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    print(
        f"\nTest examples: {len(dataset):,}"
    )

    print(
        f"Predictions: {PREDICTIONS_FILE}"
    )

    print(
        f"Metrics:     {METRICS_FILE}"
    )

    print()

    print(
        "GPU memory after evaluation:"
    )

    print(
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    print(
        f"Reserved: "
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
    )


if __name__ == "__main__":
    main()