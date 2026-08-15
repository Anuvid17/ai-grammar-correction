import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "large_gec"
)

TRAIN_FILE = DATASET_DIR / "train.csv"
VALIDATION_FILE = DATASET_DIR / "validation.csv"
TEST_FILE = DATASET_DIR / "test.csv"

MODEL_NAME = "google/flan-t5-base"

FINETUNED_MODEL_NAME = (
    PROJECT_ROOT
    / "models"
    / "grammar-t5"
)


# TRAINING CONFIGURATION

# Full 100K dataset
SMOKE_TEST = False

# Model
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

# Training
BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1

# 1 x 16 = effective batch size 16
GRADIENT_ACCUMULATION_STEPS = 16

LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01

# 3 epochs
EPOCHS = 3

# 10% warmup
WARMUP_STEPS = 1500

# Important:
# Previous FP16 run produced NaN.
# Keep FP16 disabled for stable training.
USE_FP16 = False

# Gradient checkpointing saves VRAM.
USE_GRADIENT_CHECKPOINTING = True

SEED = 42


# GPU CHECK

def check_gpu():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "\n"
            "CUDA is NOT available.\n"
            "This project is configured for GPU-only training.\n"
            "Training has been stopped."
        )

    gpu_name = torch.cuda.get_device_name(0)

    properties = torch.cuda.get_device_properties(0)

    total_memory = (
        properties.total_memory / 1024**3
    )

    print("=" * 70)
    print("GPU CONFIGURATION")
    print("=" * 70)

    print(
        f"PyTorch: {torch.__version__}"
    )

    print(
        f"CUDA runtime: {torch.version.cuda}"
    )

    print(
        f"GPU: {gpu_name}"
    )

    print(
        f"VRAM: {total_memory:.2f} GB"
    )

    print(
        f"CUDA available: "
        f"{torch.cuda.is_available()}"
    )

    print(
        f"CUDA device index: "
        f"{torch.cuda.current_device()}"
    )


# GPU MEMORY

def print_gpu_memory(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    print(
        f"Reserved: "
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
    )


# TEXT CLEANING

def clean_text(text):

    if text is None:
        return ""

    return " ".join(
        str(text).strip().split()
    )


# LOAD LOCAL DATASET

def load_local_dataset():

    print("\n" + "=" * 70)
    print("LOADING LOCAL 100K DATASET")
    print("=" * 70)

    print(
        f"\nDataset directory:\n"
        f"{DATASET_DIR}"
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    required_files = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"\nDataset file not found:\n"
                f"{file_path}\n\n"
                "Run:\n"
                "python -m src.build_large_dataset"
            )

    # --------------------------------------------------------
    # Load train
    # --------------------------------------------------------

    print("\nLoading TRAIN dataset...")

    train_dataset = load_dataset(
        "csv",
        data_files=str(TRAIN_FILE),
        split="train",
    )

    # --------------------------------------------------------
    # Load validation
    # --------------------------------------------------------

    print("Loading VALIDATION dataset...")

    validation_dataset = load_dataset(
        "csv",
        data_files=str(VALIDATION_FILE),
        split="train",
    )

    # --------------------------------------------------------
    # Load test
    # --------------------------------------------------------

    print("Loading TEST dataset...")

    test_dataset = load_dataset(
        "csv",
        data_files=str(TEST_FILE),
        split="train",
    )

    print(
        f"\nTraining examples: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test examples: "
        f"{len(test_dataset):,}"
    )

    # --------------------------------------------------------
    # Verify columns
    # --------------------------------------------------------

    required_columns = {
        "input",
        "target",
    }

    for name, dataset in [
        ("train", train_dataset),
        ("validation", validation_dataset),
        ("test", test_dataset),
    ]:

        columns = set(dataset.column_names)

        if not required_columns.issubset(columns):

            raise ValueError(
                f"{name} dataset must contain "
                f"'input' and 'target' columns.\n"
                f"Found: {columns}"
            )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
    )


# CLEAN DATASET

def clean_dataset(dataset, name):

    print(
        f"\nCleaning {name} dataset..."
    )

    def clean_example(example):

        return {
            "input": clean_text(
                example["input"]
            ),
            "target": clean_text(
                example["target"]
            ),
        }

    dataset = dataset.map(
        clean_example,
        remove_columns=dataset.column_names,
        desc=f"Cleaning {name}",
    )

    # --------------------------------------------------------
    # Remove invalid examples
    # --------------------------------------------------------

    def valid_example(example):

        return (
            bool(example["input"])
            and bool(example["target"])
        )

    dataset = dataset.filter(
        valid_example,
        desc=f"Filtering {name}",
    )

    print(
        f"{name.capitalize()} examples after cleaning: "
        f"{len(dataset):,}"
    )

    return dataset


# TOKENIZATION

def tokenize_dataset(
    dataset,
    tokenizer,
    name,
):

    print(
        f"\nTokenizing {name} dataset..."
    )

    def tokenize_function(examples):

        # FLAN-T5 instruction prefix
        inputs = [
            f"grammar: {text}"
            for text in examples["input"]
        ]

        targets = examples["target"]

        # ----------------------------------------------------
        # Input
        # ----------------------------------------------------

        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=False,
        )

        # ----------------------------------------------------
        # Target
        # ----------------------------------------------------

        labels = tokenizer(
            text_target=targets,
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding=False,
        )

        model_inputs["labels"] = (
            labels["input_ids"]
        )

        return model_inputs

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=[
            "input",
            "target",
        ],
        desc=f"Tokenizing {name}",
    )

    return tokenized


# MAIN TRAINING

def main():

    # ========================================================
    # GPU
    # ========================================================

    check_gpu()

    device = torch.device("cuda")

    print(
        f"\nUsing device: {device}"
    )

    torch.cuda.empty_cache()

    print(
        f"Initial GPU memory allocated: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    # ========================================================
    # DATASET
    # ========================================================

    (
        train_dataset,
        validation_dataset,
        test_dataset,
    ) = load_local_dataset()

    # ========================================================
    # CLEANING
    # ========================================================

    train_dataset = clean_dataset(
        train_dataset,
        "training",
    )

    validation_dataset = clean_dataset(
        validation_dataset,
        "validation",
    )

    test_dataset = clean_dataset(
        test_dataset,
        "test",
    )

    # ========================================================
    # SMOKE TEST
    # ========================================================

    if SMOKE_TEST:

        print("\n" + "=" * 70)
        print("SMOKE TEST MODE")
        print("=" * 70)

        train_dataset = train_dataset.select(
            range(
                min(
                    100,
                    len(train_dataset),
                )
            )
        )

        validation_dataset = validation_dataset.select(
            range(
                min(
                    20,
                    len(validation_dataset),
                )
            )
        )

        test_dataset = test_dataset.select(
            range(
                min(
                    20,
                    len(test_dataset),
                )
            )
        )

    else:

        print("\n" + "=" * 70)
        print("FULL 100K TRAINING MODE")
        print("=" * 70)

    print(
        f"Training examples: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test examples: "
        f"{len(test_dataset):,}"
    )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING TOKENIZER")
    print("=" * 70)

    print(
        f"Tokenizer: {MODEL_NAME}"
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    # ========================================================
    # TOKENIZATION
    # ========================================================

    tokenized_train = tokenize_dataset(
        train_dataset,
        tokenizer,
        "training",
    )

    tokenized_validation = tokenize_dataset(
        validation_dataset,
        tokenizer,
        "validation",
    )

    tokenized_test = tokenize_dataset(
        test_dataset,
        tokenizer,
        "test",
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING FLAN-T5-BASE")
    print("=" * 70)

    print(
        f"Model: {MODEL_NAME}"
    )

    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME
        )
    )

    # --------------------------------------------------------
    # IMPORTANT FOR GRADIENT CHECKPOINTING
    # --------------------------------------------------------

    model.config.use_cache = False

    print(
        f"use_cache: "
        f"{model.config.use_cache}"
    )

    print(
        f"tie_word_embeddings: "
        f"{model.config.tie_word_embeddings}"
    )

    # ========================================================
    # MOVE MODEL TO GPU
    # ========================================================

    model = model.to(device)

    print(
        "\nModel parameters currently on:",
        next(model.parameters()).device,
    )

    # ========================================================
    # GRADIENT CHECKPOINTING
    # ========================================================

    if USE_GRADIENT_CHECKPOINTING:

        model.gradient_checkpointing_enable()

        model.config.use_cache = False

        print(
            "Gradient checkpointing: ENABLED"
        )

    else:

        print(
            "Gradient checkpointing: DISABLED"
        )

    # ========================================================
    # DATA COLLATOR
    # ========================================================

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    # ========================================================
    # TRAINING ARGUMENTS
    # ========================================================

    print("\n" + "=" * 70)
    print("CONFIGURING TRAINING")
    print("=" * 70)

    actual_epochs = (
        1
        if SMOKE_TEST
        else EPOCHS
    )

    actual_warmup_steps = (
        50
        if SMOKE_TEST
        else WARMUP_STEPS
    )

    training_args = Seq2SeqTrainingArguments(

        # ----------------------------------------------------
        # Output
        # ----------------------------------------------------

        output_dir=str(
            FINETUNED_MODEL_NAME
        ),

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        eval_strategy="epoch",

        # ----------------------------------------------------
        # Saving
        # ----------------------------------------------------

        save_strategy="epoch",

        save_total_limit=2,

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logging_strategy="steps",

        logging_steps=(
            10
            if SMOKE_TEST
            else 100
        ),

        # ----------------------------------------------------
        # Optimization
        # ----------------------------------------------------

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=(
            BATCH_SIZE
        ),

        per_device_eval_batch_size=(
            EVAL_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        weight_decay=WEIGHT_DECAY,

        max_grad_norm=1.0,

        warmup_steps=actual_warmup_steps,

        num_train_epochs=actual_epochs,

        # ----------------------------------------------------
        # Precision
        # ----------------------------------------------------

        fp16=USE_FP16,

        bf16=False,

        # ----------------------------------------------------
        # Gradient checkpointing
        # ----------------------------------------------------

        gradient_checkpointing=(
            USE_GRADIENT_CHECKPOINTING
        ),

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        # ----------------------------------------------------
        # Generation
        # ----------------------------------------------------

        predict_with_generate=False,

        # ----------------------------------------------------
        # Reproducibility
        # ----------------------------------------------------

        seed=SEED,

        data_seed=SEED,

        # ----------------------------------------------------
        # DataLoader
        # ----------------------------------------------------

        dataloader_num_workers=0,

        dataloader_pin_memory=True,

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        optim="adamw_torch",

        # ----------------------------------------------------
        # Reporting
        # ----------------------------------------------------

        report_to="none",

        # ----------------------------------------------------
        # GPU ONLY
        # ----------------------------------------------------

        use_cpu=False,
    )

    # ========================================================
    # PRINT TRAINING CONFIGURATION
    # ========================================================

    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)

    print(
        f"Model: {MODEL_NAME}"
    )

    print(
        f"Train examples: "
        f"{len(tokenized_train):,}"
    )

    print(
        f"Validation examples: "
        f"{len(tokenized_validation):,}"
    )

    print(
        f"Test examples: "
        f"{len(tokenized_test):,}"
    )

    print(
        f"Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation: "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Effective batch size: "
        f"{BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Epochs: "
        f"{actual_epochs}"
    )

    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"Warmup steps: "
        f"{actual_warmup_steps}"
    )

    print(
        f"FP16: "
        f"{USE_FP16}"
    )

    print(
        f"Gradient checkpointing: "
        f"{USE_GRADIENT_CHECKPOINTING}"
    )

    print(
        f"Smoke test: "
        f"{SMOKE_TEST}"
    )

    # ========================================================
    # TRAINER
    # ========================================================

    trainer = Seq2SeqTrainer(

        model=model,

        args=training_args,

        train_dataset=tokenized_train,

        eval_dataset=tokenized_validation,

        processing_class=tokenizer,

        data_collator=data_collator,
    )

    # ========================================================
    # VERIFY GPU
    # ========================================================

    print("\n" + "=" * 70)
    print("MODEL DEVICE")
    print("=" * 70)

    print(
        "Trainer will use CUDA:",
        torch.cuda.is_available(),
    )

    print(
        "Model parameters currently on:",
        next(
            model.parameters()
        ).device,
    )

    print_gpu_memory(
        "GPU MEMORY BEFORE TRAINING"
    )

    # ========================================================
    # START TRAINING
    # ========================================================

    print("\n" + "=" * 70)
    print("STARTING GPU FINE-TUNING")
    print("=" * 70)

    train_result = trainer.train()

    # ========================================================
    # TRAINING LOSS
    # ========================================================

    print(
        "\nFinal training loss:",
        train_result.training_loss,
    )

    if (
        train_result.training_loss !=
        train_result.training_loss
    ):

        raise RuntimeError(
            "Training produced NaN loss."
        )

    if (
        train_result.training_loss ==
        float("inf")
        or
        train_result.training_loss ==
        float("-inf")
    ):

        raise RuntimeError(
            "Training produced infinite loss."
        )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    print("\n" + "=" * 70)
    print("SAVING MODEL")
    print("=" * 70)

    FINETUNED_MODEL_NAME.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainer.save_model(
        str(FINETUNED_MODEL_NAME)
    )

    tokenizer.save_pretrained(
        str(FINETUNED_MODEL_NAME)
    )

    print(
        f"\nModel saved to:\n"
        f"{FINETUNED_MODEL_NAME}"
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    validation_metrics = (
        trainer.evaluate(
            eval_dataset=tokenized_validation
        )
    )

    for key, value in validation_metrics.items():

        print(
            f"{key}: {value}"
        )

    # ========================================================
    # FINAL TEST
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL TEST SET EVALUATION")
    print("=" * 70)

    test_metrics = trainer.evaluate(
        eval_dataset=tokenized_test,
        metric_key_prefix="test",
    )

    for key, value in test_metrics.items():

        print(
            f"{key}: {value}"
        )

    # ========================================================
    # GPU MEMORY
    # ========================================================

    torch.cuda.empty_cache()

    print_gpu_memory(
        "GPU MEMORY AFTER TRAINING"
    )

    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        "\nFine-tuned model:"
    )

    print(
        FINETUNED_MODEL_NAME
    )

    print(
        "\nDataset:"
    )

    print(
        "80,000 training examples"
    )

    print(
        "10,000 validation examples"
    )

    print(
        "10,000 test examples"
    )

    print(
        "100,000 total examples"
    )


# ENTRY POINT

if __name__ == "__main__":
    main()