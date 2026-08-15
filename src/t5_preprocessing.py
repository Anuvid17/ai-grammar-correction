from transformers import AutoTokenizer

from src.config import (
    MODEL_NAME,
    MAX_INPUT_LENGTH,
    MAX_TARGET_LENGTH
)


class T5Preprocessor:

    def __init__(self):

        print(
            f"Loading tokenizer: {MODEL_NAME}"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                MODEL_NAME
            )
        )

    def preprocess(self, examples):

        inputs = [
            f"grammar: {text}"
            for text in examples["input"]
        ]

        targets = examples["target"]

        model_inputs = self.tokenizer(
            inputs,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=False
        )

        labels = self.tokenizer(
            text_target=targets,
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding=False
        )

        model_inputs["labels"] = (
            labels["input_ids"]
        )

        return model_inputs


if __name__ == "__main__":

    processor = T5Preprocessor()

    sample = {
        "input": [
            "She go to college every day.",
            "I has an apple."
        ],

        "target": [
            "She goes to college every day.",
            "I have an apple."
        ]
    }

    result = processor.preprocess(
        sample
    )

    print("\nInput IDs:")

    print(
        result["input_ids"]
    )

    print("\nLabels:")

    print(
        result["labels"]
    )