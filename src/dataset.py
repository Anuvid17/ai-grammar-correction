from datasets import load_dataset

from src.config import JFLEG_DATASET


TRAIN_DATASET = "Owishiboo/grammar-correction"


def load_training_dataset():
    """
    Load the grammar-correction training dataset.
    """

    dataset = load_dataset(TRAIN_DATASET)

    return dataset


def load_jfleg_dataset():
    """
    Load JFLEG separately for evaluation.
    """

    dataset = load_dataset(JFLEG_DATASET)

    return dataset


def inspect_training_dataset(dataset):

    print("\n" + "=" * 70)
    print("TRAINING DATASET")
    print("=" * 70)

    print(dataset)

    for split in dataset:

        print(f"\nSplit: {split}")

        print(dataset[split])

        print("\nFeatures:")

        print(
            dataset[split].features
        )

        print("\nFirst 5 examples:")

        for i in range(
            min(5, len(dataset[split]))
        ):

            print(
                f"\nExample {i + 1}:"
            )

            print(
                dataset[split][i]
            )


if __name__ == "__main__":

    dataset = load_training_dataset()

    inspect_training_dataset(
        dataset
    )