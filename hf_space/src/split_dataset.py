from datasets import load_dataset

from src.config import (
    TRAIN_DATASET,
    VALIDATION_SIZE,
    SEED
)


def clean_text(text):
    """
    Normalize whitespace while preserving
    the actual sentence content.
    """

    if text is None:
        return ""

    return " ".join(
        str(text).strip().split()
    )


def clean_dataset(dataset):
    """
    Keep only input and target columns
    and normalize their text.
    """

    def clean_example(example):

        return {
            "input": clean_text(
                example["input"]
            ),
            "target": clean_text(
                example["target"]
            )
        }

    dataset = dataset.map(
        clean_example,
        remove_columns=dataset.column_names
    )

    return dataset


def remove_invalid_examples(dataset):
    """
    Remove empty examples and examples
    where input == target.
    """

    def is_valid(example):

        return (
            bool(example["input"])
            and bool(example["target"])
            and example["input"] != example["target"]
        )

    return dataset.filter(
        is_valid
    )


def create_train_validation_split():

    print("=" * 70)
    print("LOADING TRAINING DATASET")
    print("=" * 70)

    dataset = load_dataset(
        TRAIN_DATASET
    )

    dataset = dataset["train"]

    print(
        f"Original dataset size: "
        f"{len(dataset)}"
    )

    # Clean and remove metadata
    dataset = clean_dataset(
        dataset
    )

    # Remove invalid pairs
    dataset = remove_invalid_examples(
        dataset
    )

    print(
        f"Valid examples: "
        f"{len(dataset)}"
    )

    # Train/validation split
    split = dataset.train_test_split(
        test_size=VALIDATION_SIZE,
        seed=SEED
    )

    train_dataset = split["train"]

    validation_dataset = split["test"]

    print(
        f"Training examples: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation examples: "
        f"{len(validation_dataset)}"
    )

    print("\nTraining features:")

    print(
        train_dataset.features
    )

    print("\nTraining example:")

    print(
        train_dataset[0]
    )

    print("\nValidation example:")

    print(
        validation_dataset[0]
    )

    return (
        train_dataset,
        validation_dataset
    )


if __name__ == "__main__":

    create_train_validation_split()