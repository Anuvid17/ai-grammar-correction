"""
Build a large Grammar Error Correction dataset.

Target:
    Train      : 80,000
    Validation : 10,000
    Test       : 10,000
    Total      : 100,000

This implementation intentionally DOES NOT import:
    datasets
    pyarrow

because Windows Application Control is blocking pyarrow.dataset DLLs.
"""

from pathlib import Path
import csv
import json
import random
import re
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_SIZE = 80_000
VALIDATION_SIZE = 10_000
TEST_SIZE = 10_000

TOTAL_SIZE = TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE

SEED = 42

OUTPUT_DIR = Path("data") / "processed" / "large_gec"

RAW_DIR = Path("data") / "raw" / "large_sources"


# ============================================================
# DATASET SOURCES
# ============================================================

DATASETS = [
    "Owishiboo/grammar-correction",
    "LittleTaro/GrammarCorrection",
    "huynhson/GrammarCorrection",
    "huynhson/GrammarCorrectionData",
    "longueirar/grammar_and_conversational_correction",
    "sarayusapa/Grammar_Error_Correction",
    "PES1UG22CS292/grammar_correction_synthetic_data",
]


# ============================================================
# RANDOM SEED
# ============================================================

random.seed(SEED)


# ============================================================
# HELPERS
# ============================================================

def clean_text(text: Any) -> str:
    """
    Normalize text without destroying the grammatical structure.
    """

    if text is None:
        return ""

    text = str(text)

    # Remove null characters
    text = text.replace("\x00", " ")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Strip surrounding whitespace
    text = text.strip()

    return text


def is_valid_pair(source: Any, target: Any) -> bool:
    """
    Basic quality filtering.
    """

    source = clean_text(source)
    target = clean_text(target)

    if not source or not target:
        return False

    # Avoid extremely short examples
    if len(source.split()) < 2:
        return False

    if len(target.split()) < 2:
        return False

    # Avoid extremely long examples
    if len(source) > 1000:
        return False

    if len(target) > 1000:
        return False

    # Source and target should not be identical
    if source.lower() == target.lower():
        return False

    return True


def normalize_columns(row: dict) -> tuple[str | None, str | None]:
    """
    Try to identify incorrect/source and corrected/target columns.
    """

    normalized = {
        str(k).lower().strip(): v
        for k, v in row.items()
    }

    source_candidates = [
        "input",
        "source",
        "src",
        "incorrect",
        "incorrect_text",
        "original",
        "sentence",
        "text",
        "error",
        "errors",
    ]

    target_candidates = [
        "target",
        "correct",
        "corrected",
        "corrected_text",
        "reference",
        "output",
        "label",
        "correction",
        "corrections",
    ]

    source = None
    target = None

    for column in source_candidates:
        if column in normalized:
            source = normalized[column]
            break

    for column in target_candidates:
        if column in normalized:
            target = normalized[column]
            break

    return source, target


def read_csv_file(path: Path) -> list[tuple[str, str]]:
    """
    Read CSV without pandas or pyarrow.
    """

    pairs = []

    encodings = [
        "utf-8",
        "utf-8-sig",
        "latin-1",
    ]

    for encoding in encodings:

        try:

            with open(
                path,
                "r",
                encoding=encoding,
                newline=""
            ) as f:

                reader = csv.DictReader(f)

                for row in reader:

                    source, target = normalize_columns(row)

                    if is_valid_pair(source, target):

                        pairs.append(
                            (
                                clean_text(source),
                                clean_text(target)
                            )
                        )

            return pairs

        except UnicodeDecodeError:
            continue

        except Exception as e:
            print(
                f"CSV read error: {path.name}: {e}"
            )
            return []

    return []


def read_json_file(path: Path) -> list[tuple[str, str]]:
    """
    Read JSON / JSONL files.
    """

    pairs = []

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            if path.suffix.lower() == ".jsonl":

                data = [
                    json.loads(line)
                    for line in f
                    if line.strip()
                ]

            else:

                data = json.load(f)

                if isinstance(data, dict):

                    # Common Hugging Face structures
                    if "data" in data:
                        data = data["data"]

                    elif "train" in data:
                        data = data["train"]

                    else:
                        data = [data]

        if not isinstance(data, list):
            return pairs

        for item in data:

            if not isinstance(item, dict):
                continue

            source, target = normalize_columns(item)

            if is_valid_pair(source, target):

                pairs.append(
                    (
                        clean_text(source),
                        clean_text(target)
                    )
                )

    except Exception as e:

        print(
            f"JSON read error: {path.name}: {e}"
        )

    return pairs


def read_text_file(path: Path) -> list[tuple[str, str]]:
    """
    Read simple text files.

    Supports:
        incorrect<TAB>correct
    """

    pairs = []

    try:

        with open(
            path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                if "\t" in line:

                    source, target = line.split(
                        "\t",
                        1
                    )

                    if is_valid_pair(
                        source,
                        target
                    ):

                        pairs.append(
                            (
                                clean_text(source),
                                clean_text(target)
                            )
                        )

    except Exception as e:

        print(
            f"Text read error: {path.name}: {e}"
        )

    return pairs


def read_file(path: Path) -> list[tuple[str, str]]:
    """
    Select appropriate parser.
    """

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return read_csv_file(path)

    if suffix in [".json", ".jsonl"]:
        return read_json_file(path)

    if suffix in [".txt", ".tsv"]:
        return read_text_file(path)

    return []


# ============================================================
# DOWNLOAD DATASET FILES
# ============================================================

def download_dataset(repo_id: str) -> list[Path]:

    print()
    print("=" * 70)
    print(f"DATASET: {repo_id}")
    print("=" * 70)

    api = HfApi()

    try:

        files = api.list_repo_files(
            repo_id=repo_id,
            repo_type="dataset"
        )

    except Exception as e:

        print(
            f"Could not access {repo_id}: {e}"
        )

        return []

    supported = []

    for filename in files:

        lower = filename.lower()

        if lower.endswith(
            (
                ".csv",
                ".json",
                ".jsonl",
                ".txt",
                ".tsv"
            )
        ):

            supported.append(filename)

    print(
        f"Supported files found: {len(supported)}"
    )

    downloaded = []

    for filename in supported:

        try:

            print(
                f"Downloading: {filename}"
            )

            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset"
            )

            downloaded.append(
                Path(path)
            )

        except Exception as e:

            print(
                f"Skipping {filename}: {e}"
            )

    return downloaded


# ============================================================
# COLLECT ALL DATA
# ============================================================

def collect_data():

    all_pairs = []

    seen = set()

    print()
    print("=" * 70)
    print("COLLECTING GRAMMAR CORRECTION DATA")
    print("=" * 70)

    for repo_id in DATASETS:

        files = download_dataset(repo_id)

        repo_pairs = []

        for file_path in files:

            pairs = read_file(file_path)

            print(
                f"  {file_path.name}: "
                f"{len(pairs)} pairs"
            )

            repo_pairs.extend(pairs)

        before = len(repo_pairs)

        # Deduplicate inside dataset
        unique_repo_pairs = []

        for source, target in repo_pairs:

            key = (
                source.lower(),
                target.lower()
            )

            if key not in seen:

                seen.add(key)

                unique_repo_pairs.append(
                    (
                        source,
                        target
                    )
                )

        print(
            f"  Unique pairs added: "
            f"{len(unique_repo_pairs)}"
        )

        all_pairs.extend(
            unique_repo_pairs
        )

        print(
            f"  Total collected: "
            f"{len(all_pairs)}"
        )

    return all_pairs


# ============================================================
# SYNTHETIC DATA AUGMENTATION
# ============================================================

def introduce_noise(sentence: str) -> str:

    words = sentence.split()

    if len(words) < 4:
        return sentence

    operation = random.choice(
        [
            "remove_article",
            "duplicate_word",
            "remove_word",
            "lowercase",
            "remove_punctuation",
            "swap_words",
        ]
    )

    words_copy = words.copy()

    if operation == "remove_article":

        articles = {
            "a",
            "an",
            "the"
        }

        for i, word in enumerate(words_copy):

            if word.lower() in articles:

                del words_copy[i]
                break

    elif operation == "duplicate_word":

        index = random.randrange(
            len(words_copy)
        )

        words_copy.insert(
            index,
            words_copy[index]
        )

    elif operation == "remove_word":

        index = random.randrange(
            len(words_copy)
        )

        del words_copy[index]

    elif operation == "lowercase":

        words_copy[0] = words_copy[0].lower()

    elif operation == "remove_punctuation":

        words_copy = [
            re.sub(
                r"[,.!?;:]",
                "",
                word
            )
            for word in words_copy
        ]

    elif operation == "swap_words":

        if len(words_copy) >= 2:

            i = random.randrange(
                len(words_copy) - 1
            )

            words_copy[i], words_copy[i + 1] = (
                words_copy[i + 1],
                words_copy[i]
            )

    result = " ".join(words_copy)

    return result


def augment_data(
    pairs: list[tuple[str, str]],
    target_size: int
) -> list[tuple[str, str]]:

    print()
    print("=" * 70)
    print("DATA AUGMENTATION")
    print("=" * 70)

    print(
        f"Current pairs: {len(pairs)}"
    )

    if len(pairs) >= target_size:

        return pairs[:target_size]

    augmented = list(pairs)

    while len(augmented) < target_size:

        source, target = random.choice(
            pairs
        )

        noisy_source = introduce_noise(
            target
        )

        if (
            noisy_source
            and noisy_source.lower()
            != target.lower()
        ):

            augmented.append(
                (
                    noisy_source,
                    target
                )
            )

        if len(augmented) % 5000 == 0:

            print(
                f"Generated: "
                f"{len(augmented)}/{target_size}"
            )

    return augmented


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(
    pairs: list[tuple[str, str]],
    path: Path
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "input",
                "target"
            ]
        )

        for source, target in pairs:

            writer.writerow(
                [
                    source,
                    target
                ]
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("LARGE GEC DATASET BUILDER")
    print("=" * 70)

    print()
    print(
        f"Target total: {TOTAL_SIZE:,}"
    )

    print(
        f"Train:       {TRAIN_SIZE:,}"
    )

    print(
        f"Validation:  {VALIDATION_SIZE:,}"
    )

    print(
        f"Test:        {TEST_SIZE:,}"
    )

    # Collect real data

    pairs = collect_data()

    print()
    print("=" * 70)
    print("COLLECTION COMPLETE")
    print("=" * 70)

    print(
        f"Unique real pairs: {len(pairs):,}"
    )

    if not pairs:

        raise RuntimeError(
            "No valid grammar correction pairs were found."
        )

    # Shuffle

    random.shuffle(pairs)

    # Expand to 100K

    if len(pairs) < TOTAL_SIZE:

        pairs = augment_data(
            pairs,
            TOTAL_SIZE
        )

    else:

        pairs = pairs[:TOTAL_SIZE]

    # Final shuffle
    random.shuffle(pairs)

    # Split

    train_pairs = pairs[
        :TRAIN_SIZE
    ]

    validation_pairs = pairs[
        TRAIN_SIZE:
        TRAIN_SIZE + VALIDATION_SIZE
    ]

    test_pairs = pairs[
        TRAIN_SIZE + VALIDATION_SIZE:
    ]

    # Save

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = (
        OUTPUT_DIR /
        "train.csv"
    )

    validation_path = (
        OUTPUT_DIR /
        "validation.csv"
    )

    test_path = (
        OUTPUT_DIR /
        "test.csv"
    )

    all_path = (
        OUTPUT_DIR /
        "all.csv"
    )

    save_csv(
        train_pairs,
        train_path
    )

    save_csv(
        validation_pairs,
        validation_path
    )

    save_csv(
        test_pairs,
        test_path
    )

    save_csv(
        pairs,
        all_path
    )

    # Statistics

    print()
    print("=" * 70)
    print("DATASET BUILD COMPLETE")
    print("=" * 70)

    print(
        f"Train:       {len(train_pairs):,}"
    )

    print(
        f"Validation:  {len(validation_pairs):,}"
    )

    print(
        f"Test:        {len(test_pairs):,}"
    )

    print(
        f"Total:       {len(pairs):,}"
    )

    print()
    print("Files:")

    print(
        train_path
    )

    print(
        validation_path
    )

    print(
        test_path
    )

    print(
        all_path
    )

    print()
    print("Example:")

    for source, target in train_pairs[:3]:

        print()
        print(
            "INPUT :",
            source
        )

        print(
            "TARGET:",
            target
        )


if __name__ == "__main__":
    main()