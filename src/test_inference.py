import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "models/grammar-t5"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("GRAMMAR CORRECTION INFERENCE TEST")
print("=" * 70)

print(f"Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

sentences = [
    "She go to school yesterday.",
    "He don't likes playing football.",
    "I has a meeting tomorrow.",
    "They was going to the market.",
    "This are a very good book."
]

print("\n" + "=" * 70)
print("PREDICTIONS")
print("=" * 70)

for sentence in sentences:

    prompt = "grammar: " + sentence

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=128,
        truncation=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=4,
            early_stopping=True
        )

    corrected = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\nINPUT:")
    print(sentence)

    print("\nCORRECTED:")
    print(corrected)

    print("-" * 70)

print("\nInference test completed.")