from transformers import AutoTokenizer

from src.config import MODEL_NAME


def load_tokenizer():
    """
    Load tokenizer corresponding to the selected model.
    """

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    return tokenizer


if __name__ == "__main__":

    tokenizer = load_tokenizer()

    text = "grammar: She go to college every day."

    tokens = tokenizer(
        text,
        return_tensors="pt"
    )

    print("Input IDs:")
    print(tokens["input_ids"])

    print("\nAttention Mask:")
    print(tokens["attention_mask"])

    print("\nDecoded:")
    print(
        tokenizer.decode(
            tokens["input_ids"][0],
            skip_special_tokens=True
        )
    )