import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_ID = "anuvid/ai-grammar-correction-model"

print(f"Loading tokenizer & model from Hugging Face: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.eval()
print("Model loaded successfully!")


def correct_grammar(text):
    if not text or not text.strip():
        return "", ""

    input_text = text.strip()
    prompt = f"grammar: {input_text}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

    corrected = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Generate side-by-side diff status
    if input_text.lower() == corrected.lower():
        status = "✅ No grammatical errors detected."
    else:
        status = "✨ Corrected grammatical errors."

    return corrected, status


with gr.Blocks(
    title="AI Grammar Correction System",
    theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
) as demo:

    gr.Markdown(
        """
        # 📝 AI Grammar Correction System
        High-precision Grammatical Error Correction powered by a fine-tuned **Google FLAN-T5-base** transformer model ([anuvid/ai-grammar-correction-model](https://huggingface.co/anuvid/ai-grammar-correction-model)).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_box = gr.Textbox(
                label="Input Sentence",
                placeholder="Enter a sentence with grammatical errors (e.g., 'She go to college every day.')...",
                lines=4
            )
            submit_btn = gr.Button("✨ Correct Grammar", variant="primary", size="lg")

            gr.Examples(
                examples=[
                    ["She go to college every day."],
                    ["He have a beautiful car."],
                    ["Yesterday I go to market and buyed apples."],
                    ["They is going to school right now."],
                    ["I has an apple in my bag."]
                ],
                inputs=input_box,
                label="Preset Error Examples"
            )

        with gr.Column(scale=1):
            output_box = gr.Textbox(
                label="Corrected Output",
                lines=4,
                interactive=False
            )
            status_box = gr.Markdown(value="*Enter text on the left and click 'Correct Grammar'.*")

    submit_btn.click(
        fn=correct_grammar,
        inputs=input_box,
        outputs=[output_box, status_box]
    )

    gr.Markdown(
        """
        ---
        ### 📊 Model Benchmark Results (Test Set)
        - **BLEU**: `0.6869` | **GLEU**: `0.8311` | **ROUGE-1**: `0.8819` | **ROUGE-L**: `0.8748`
        - Trained on **100,000 sentence pairs** (80k train / 10k val / 10k test).
        """
    )

if __name__ == "__main__":
    demo.launch()
