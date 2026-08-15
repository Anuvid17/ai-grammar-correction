from datasets import Dataset


def create_dataset(pairs):
    """
    Create a Hugging Face Dataset from
    incorrect/correct sentence pairs.
    """

    if not pairs:
        raise ValueError(
            "No grammar correction pairs found."
        )

    dataset = Dataset.from_list(pairs)

    return dataset


def validate_pairs(pairs):
    """
    Validate grammar correction pairs.
    """

    valid_pairs = []

    for pair in pairs:

        if "incorrect" not in pair:
            continue

        if "correct" not in pair:
            continue

        incorrect = str(
            pair["incorrect"]
        ).strip()

        correct = str(
            pair["correct"]
        ).strip()

        if not incorrect:
            continue

        if not correct:
            continue

        if incorrect == correct:
            continue

        valid_pairs.append(
            {
                "incorrect": incorrect,
                "correct": correct
            }
        )

    return valid_pairs


def print_statistics(pairs):

    print("\n" + "=" * 60)
    print("GEC DATASET STATISTICS")
    print("=" * 60)

    print(
        f"Total pairs: {len(pairs)}"
    )

    if not pairs:
        return

    incorrect_lengths = [
        len(pair["incorrect"].split())
        for pair in pairs
    ]

    correct_lengths = [
        len(pair["correct"].split())
        for pair in pairs
    ]

    print(
        f"Average incorrect length: "
        f"{sum(incorrect_lengths) / len(incorrect_lengths):.2f}"
    )

    print(
        f"Average correct length: "
        f"{sum(correct_lengths) / len(correct_lengths):.2f}"
    )


if __name__ == "__main__":

    sample_pairs = [
        {
            "incorrect": "She go to school.",
            "correct": "She goes to school."
        },
        {
            "incorrect": "I has an apple.",
            "correct": "I have an apple."
        },
        {
            "incorrect": "They is happy.",
            "correct": "They are happy."
        }
    ]

    valid_pairs = validate_pairs(
        sample_pairs
    )

    print_statistics(
        valid_pairs
    )