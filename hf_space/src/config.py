import os
from pathlib import Path


# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs"


RAW_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PROCESSED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# DATASETS

TRAIN_DATASET = (
    "Owishiboo/grammar-correction"
)

JFLEG_DATASET = (
    "jhu-clsp/jfleg"
)


# MODELS

BASE_MODEL_NAME = (
    "google/flan-t5-base"
)

HF_MODEL_ID = (
    "anuvid/ai-grammar-correction-model"
)

MODEL_NAME = BASE_MODEL_NAME

LOCAL_MODEL_PATH = MODEL_DIR / "grammar-t5"

# Support MODEL_ID or MODEL_PATH environment variables for cloud production
ENV_MODEL_PATH = os.environ.get("MODEL_ID") or os.environ.get("MODEL_PATH")

if ENV_MODEL_PATH:
    FINETUNED_MODEL_NAME = ENV_MODEL_PATH
elif LOCAL_MODEL_PATH.exists() and (LOCAL_MODEL_PATH / "config.json").exists():
    FINETUNED_MODEL_NAME = str(LOCAL_MODEL_PATH)
else:
    FINETUNED_MODEL_NAME = HF_MODEL_ID


# TOKENIZATION

MAX_INPUT_LENGTH = 128

MAX_TARGET_LENGTH = 128


# DATASET SPLIT

VALIDATION_SIZE = 0.10

SEED = 42


# GPU TRAINING

BATCH_SIZE = 1

EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 16

LEARNING_RATE = 3e-5

EPOCHS = 3

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.1


# GPU SETTINGS
SMOKE_TEST = False

USE_FP16 = False

USE_GRADIENT_CHECKPOINTING = True