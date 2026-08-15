import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from src.config import (
    FINETUNED_MODEL_NAME,
    MAX_INPUT_LENGTH,
    MAX_TARGET_LENGTH,
)


class GrammarCorrector:

    def __init__(self):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"Using device: {self.device}"
        )

        print(
            f"Loading tokenizer & model from: {FINETUNED_MODEL_NAME}"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                FINETUNED_MODEL_NAME
            )
        )

        print(
            "Loading fine-tuned model..."
        )

        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                FINETUNED_MODEL_NAME
            )
        )

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        print(
            "Grammar correction model loaded."
        )

    def correct(
        self,
        text
    ):

        if not text or not text.strip():

            return ""

        prompt = (
            f"grammar: {text.strip()}"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_LENGTH
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_length=MAX_TARGET_LENGTH,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )

        result = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return result.strip()


def main():

    corrector = GrammarCorrector()

    examples = [
        "She go to college every day.",
        "He have a beautiful car.",
        "I has an apple.",
        "They is going to school.",
        "Yesterday I go to market."
    ]

    print(
        "\n" + "=" * 70
    )

    for sentence in examples:

        corrected = corrector.correct(
            sentence
        )

        print(
            "\nOriginal :",
            sentence
        )

        print(
            "Corrected:",
            corrected
        )


if __name__ == "__main__":
    main()