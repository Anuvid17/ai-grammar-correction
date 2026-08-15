import csv
from pathlib import Path

from src.config import PROCESSED_DATA_DIR


def clean_text(text):
    """
    Basic text normalization.
    """

    if text is None:
        return ""

    text = str(text)

    # Remove leading/trailing spaces
    text = text.strip()

    # Normalize multiple spaces
    text = " ".join(text.split())

    return text


def create_training_csv(
    input_file,
    output_file=None
):
    """
    Convert raw grammar data into:

        incorrect,correct

    CSV format.
    """

    input_file = Path(input_file)

    if output_file is None:
        output_file = (
            PROCESSED_DATA_DIR /
            "grammar_train.csv"
        )

    output_file = Path(output_file)

    pairs = []

    with open(
        input_file,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            incorrect = clean_text(
                row["incorrect"]
            )

            correct = clean_text(
                row["correct"]
            )

            if not incorrect or not correct:
                continue

            if incorrect == correct:
                continue

            pairs.append(
                {
                    "incorrect": incorrect,
                    "correct": correct
                }
            )

    with open(
        output_file,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "incorrect",
                "correct"
            ]
        )

        writer.writeheader()

        writer.writerows(pairs)

    print(
        f"Created {len(pairs)} training pairs."
    )

    print(
        f"Saved to: {output_file}"
    )


if __name__ == "__main__":

    print(
        "Training data preparation module"
    )

    print(
        "Expected input format:"
    )

    print(
        "incorrect,correct"
    )

    print(
        '"She go home.","She goes home."'
    )