import re


def clean_text(text: str) -> str:
    """
    Basic text cleaning.
    """

    if text is None:
        return ""

    # Convert to string
    text = str(text)

    # Remove leading/trailing whitespace
    text = text.strip()

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text


def prepare_input(text: str) -> str:
    """
    Add task prefix required by T5.
    """

    text = clean_text(text)

    return f"grammar: {text}"


def preprocess_example(example):
    """
    Preprocess a dataset example.
    """

    example["input_text"] = prepare_input(
        example["sentence"]
    )

    return example