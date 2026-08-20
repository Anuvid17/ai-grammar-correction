# from pathlib import Path

# import gradio as gr
# import torch
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# # ============================================================
# # CONFIGURATION
# # ============================================================

# BASE_DIR = Path(__file__).resolve().parent

# # Local fine-tuned model
# MODEL_DIR = BASE_DIR / "models" / "grammar-t5"

# # Device
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# print("=" * 60)
# print("AI GRAMMAR CORRECTION")
# print("=" * 60)
# print(f"Model path : {MODEL_DIR}")
# print(f"Device     : {DEVICE}")

# if torch.cuda.is_available():
#     print(f"GPU        : {torch.cuda.get_device_name(0)}")


# # ============================================================
# # LOAD TOKENIZER
# # ============================================================

# print("\nLoading tokenizer...")

# tokenizer = AutoTokenizer.from_pretrained(
#     str(MODEL_DIR)
# )


# # ============================================================
# # LOAD MODEL
# # ============================================================

# print("Loading fine-tuned FLAN-T5 model...")

# model = AutoModelForSeq2SeqLM.from_pretrained(
#     str(MODEL_DIR)
# )

# model.to(DEVICE)
# model.eval()

# print("Model loaded successfully!")
# print("=" * 60)


# # ============================================================
# # GRAMMAR CORRECTION
# # ============================================================

# def correct_grammar(text):
#     """
#     Correct grammatical errors using the fine-tuned FLAN-T5 model.
#     """

#     if not text or not text.strip():
#         return "", ""

#     original_text = text.strip()

#     # IMPORTANT:
#     # Keep this prompt consistent with the format used during training.
#     prompt = f"Correct the grammar: {original_text}"

#     # Tokenize
#     inputs = tokenizer(
#         prompt,
#         return_tensors="pt",
#         truncation=True,
#         max_length=256
#     )

#     # Move tensors to GPU/CPU
#     inputs = {
#         key: value.to(DEVICE)
#         for key, value in inputs.items()
#     }

#     # Generate correction
#     with torch.no_grad():

#         outputs = model.generate(
#             **inputs,

#             # Generation parameters
#             max_length=256,
#             num_beams=4,

#             # Avoid unnecessary repetition
#             no_repeat_ngram_size=2,

#             # Stop when generation is complete
#             early_stopping=True
#         )

#     # Decode
#     corrected_text = tokenizer.decode(
#         outputs[0],
#         skip_special_tokens=True
#     )

#     corrected_text = corrected_text.strip()

#     return original_text, corrected_text


# # ============================================================
# # WORD / CHARACTER COUNTER
# # ============================================================

# def update_count(text):
#     """
#     Updates word and character count.
#     """

#     if not text:
#         return "Word count: 0", "Characters: 0"

#     words = len(text.split())
#     characters = len(text)

#     return (
#         f"Word count: {words}",
#         f"Characters: {characters}"
#     )


# # ============================================================
# # CLEAR FUNCTION
# # ============================================================

# def clear_all():
#     return (
#         "",
#         "",
#         "",
#         "Word count: 0",
#         "Characters: 0"
#     )


# # ============================================================
# # COPY JAVASCRIPT
# # ============================================================

# copy_js = """
# async () => {
#     const text = document.querySelector(
#         '#corrected-text textarea'
#     );

#     if (text) {
#         await navigator.clipboard.writeText(text.value);
#     }
# }
# """


# # ============================================================
# # CUSTOM CSS
# # ============================================================

# css = """

# /* ============================================================
#    GLOBAL
#    ============================================================ */

# body {
#     margin: 0 !important;

#     background:
#         radial-gradient(
#             circle at 20% 10%,
#             rgba(90, 70, 190, 0.15),
#             transparent 35%
#         ),
#         radial-gradient(
#             circle at 90% 80%,
#             rgba(20, 150, 130, 0.10),
#             transparent 35%
#         ),
#         #090d16 !important;

#     color: #f1f3fa !important;

#     font-family:
#         Inter,
#         ui-sans-serif,
#         system-ui,
#         -apple-system,
#         BlinkMacSystemFont,
#         "Segoe UI",
#         sans-serif !important;
# }


# /* ============================================================
#    GRADIO MAIN CONTAINER
#    ============================================================ */

# .gradio-container {
#     max-width: 900px !important;

#     margin: 0 auto !important;

#     padding: 35px 20px 45px !important;
# }


# /* ============================================================
#    REMOVE DEFAULT GRADIO FOOTER
#    ============================================================ */

# footer {
#     display: none !important;
# }


# /* ============================================================
#    HEADER
#    ============================================================ */

# .header {
#     text-align: center;

#     margin-bottom: 38px;
# }


# /* ============================================================
#    BADGES
#    ============================================================ */

# .badges {
#     display: flex;

#     justify-content: center;

#     align-items: center;

#     gap: 14px;

#     margin-bottom: 28px;
# }


# .model-badge {
#     display: inline-flex;

#     align-items: center;

#     gap: 8px;

#     padding: 8px 15px;

#     border-radius: 20px;

#     border: 1px solid
#         rgba(112, 91, 255, 0.38);

#     background:
#         rgba(84, 70, 180, 0.13);

#     color: #aaaaff;

#     font-size: 12px;

#     font-weight: 700;

#     letter-spacing: 0.4px;
# }


# .backend-badge {
#     display: inline-flex;

#     align-items: center;

#     gap: 8px;

#     padding: 8px 15px;

#     border-radius: 20px;

#     border: 1px solid
#         rgba(255,255,255,0.08);

#     background:
#         rgba(255,255,255,0.035);

#     color: #e4e6ed;

#     font-size: 12px;

#     font-weight: 600;
# }


# .green-dot {
#     width: 7px;

#     height: 7px;

#     border-radius: 50%;

#     background: #22c55e;

#     box-shadow:
#         0 0 8px
#         rgba(34,197,94,0.8);
# }


# /* ============================================================
#    TITLE
#    ============================================================ */

# .title {
#     margin: 0;

#     font-size: 38px;

#     line-height: 1.15;

#     font-weight: 750;

#     letter-spacing: -1px;

#     color: #f4f5fb;
# }


# /* ============================================================
#    SUBTITLE
#    ============================================================ */

# .subtitle {
#     margin-top: 14px;

#     color: #9299ad;

#     font-size: 16px;

#     line-height: 1.6;
# }


# /* ============================================================
#    INPUT CARD
#    ============================================================ */

# .input-card {
#     background:
#         rgba(18, 22, 35, 0.94);

#     border:
#         1px solid
#         rgba(255,255,255,0.09);

#     border-radius: 16px;

#     padding: 25px;

#     box-shadow:
#         0 20px 60px
#         rgba(0,0,0,0.28);

#     margin-bottom: 25px;
# }


# /* ============================================================
#    TEXTAREA
#    ============================================================ */

# #input-text textarea {

#     background:
#         #0e1321 !important;

#     color:
#         #e9ebf3 !important;

#     border:
#         1px solid
#         rgba(255,255,255,0.09) !important;

#     border-radius:
#         11px !important;

#     font-size:
#         16px !important;

#     line-height:
#         1.7 !important;

#     padding:
#         20px !important;

#     min-height:
#         155px !important;

#     resize:
#         vertical !important;

#     box-shadow:
#         none !important;
# }


# #input-text textarea:focus {

#     border-color:
#         rgba(115, 90, 255, 0.7) !important;

#     box-shadow:
#         0 0 0 2px
#         rgba(115,90,255,0.10) !important;
# }


# /* ============================================================
#    INPUT BOTTOM ROW
#    ============================================================ */

# .counter {
#     background: transparent !important;

#     border: none !important;

#     color: #858b9d !important;

#     font-size: 13px !important;

#     padding-top: 10px !important;
# }


# /* ============================================================
#    CLEAR BUTTON
#    ============================================================ */

# .clear-btn {

#     background:
#         transparent !important;

#     border:
#         none !important;

#     color:
#         #858b9d !important;

#     font-size:
#         13px !important;
# }


# /* ============================================================
#    CORRECT BUTTON
#    ============================================================ */

# .correct-btn {

#     background:
#         linear-gradient(
#             135deg,
#             #7356f5,
#             #6548df
#         ) !important;

#     color:
#         white !important;

#     border:
#         none !important;

#     border-radius:
#         9px !important;

#     font-weight:
#         700 !important;

#     font-size:
#         14px !important;

#     min-height:
#         42px !important;

#     box-shadow:
#         0 8px 25px
#         rgba(102,76,235,0.25) !important;

#     transition:
#         all 0.2s ease !important;
# }


# .correct-btn:hover {

#     transform:
#         translateY(-1px);

#     box-shadow:
#         0 10px 30px
#         rgba(102,76,235,0.38) !important;
# }


# /* ============================================================
#    RESULT CARD
#    ============================================================ */

# .result-card {

#     background:
#         rgba(18, 22, 35, 0.94);

#     border:
#         1px solid
#         rgba(255,255,255,0.09);

#     border-radius:
#         16px;

#     padding:
#         25px;

#     margin-bottom:
#         25px;
# }


# /* ============================================================
#    RESULT HEADER
#    ============================================================ */

# .result-header {

#     display:
#         flex;

#     align-items:
#         center;

#     justify-content:
#         space-between;

#     margin-bottom:
#         18px;
# }


# .result-title {

#     display:
#         flex;

#     align-items:
#         center;

#     gap:
#         8px;

#     font-size:
#         16px;

#     font-weight:
#         700;

#     color:
#         #f1f3f7;
# }


# .check {

#     color:
#         #28d7a0;

#     font-size:
#         19px;
# }


# /* ============================================================
#    RESULT BOXES
#    ============================================================ */

# .result-box {

#     background:
#         #0e1321;

#     border:
#         1px solid
#         rgba(255,255,255,0.07);

#     border-radius:
#         10px;

#     padding:
#         18px;

#     min-height:
#         90px;
# }


# .result-box.corrected {

#     border-color:
#         rgba(38,207,159,0.38);

#     background:
#         rgba(22,40,42,0.55);
# }


# /* ============================================================
#    RESULT LABEL
#    ============================================================ */

# .result-label {

#     font-size:
#         11px;

#     font-weight:
#         700;

#     letter-spacing:
#         0.5px;

#     color:
#         #858b9d;

#     margin-bottom:
#         12px;
# }


# .corrected-label {

#     color:
#         #27cf9d;
# }


# /* ============================================================
#    RESULT TEXT
#    ============================================================ */

# .result-text {

#     color:
#         #e7e9ef;

#     font-size:
#         15px;

#     line-height:
#         1.6;
# }


# /* ============================================================
#    ORIGINAL OUTPUT
#    ============================================================ */

# #original-text textarea {

#     background:
#         #0e1321 !important;

#     color:
#         #e7e9ef !important;

#     border:
#         1px solid
#         rgba(255,255,255,0.07) !important;

#     border-radius:
#         10px !important;

#     font-size:
#         15px !important;

#     line-height:
#         1.6 !important;

#     padding:
#         18px !important;
# }


# /* ============================================================
#    CORRECTED OUTPUT
#    ============================================================ */

# #corrected-text textarea {

#     background:
#         rgba(22,40,42,0.55) !important;

#     color:
#         #e7e9ef !important;

#     border:
#         1px solid
#         rgba(38,207,159,0.38) !important;

#     border-radius:
#         10px !important;

#     font-size:
#         15px !important;

#     line-height:
#         1.6 !important;

#     padding:
#         18px !important;
# }


# /* ============================================================
#    COPY BUTTON
#    ============================================================ */

# .copy-btn {

#     background:
#         #1b202d !important;

#     border:
#         1px solid
#         rgba(255,255,255,0.08) !important;

#     color:
#         #e4e6ec !important;

#     border-radius:
#         8px !important;

#     font-size:
#         12px !important;

#     font-weight:
#         600 !important;

#     margin-top:
#         8px !important;
# }


# /* ============================================================
#    EXAMPLES
#    ============================================================ */

# .examples-card {

#     background:
#         rgba(18,22,35,0.94);

#     border:
#         1px solid
#         rgba(255,255,255,0.09);

#     border-radius:
#         16px;

#     padding:
#         22px;
# }


# .examples-title {

#     color:
#         #9ba1b2;

#     font-size:
#         14px;

#     font-weight:
#         600;

#     margin-bottom:
#         15px;
# }


# /* ============================================================
#    EXAMPLE BUTTONS
#    ============================================================ */

# .example-btn {

#     background:
#         #121827 !important;

#     border:
#         1px solid
#         rgba(255,255,255,0.07) !important;

#     color:
#         #d9dce5 !important;

#     border-radius:
#         7px !important;

#     font-size:
#         12px !important;

#     font-weight:
#         500 !important;

#     min-height:
#         34px !important;
# }


# .example-btn:hover {

#     border-color:
#         rgba(115,90,255,0.45) !important;

#     color:
#         #ffffff !important;
# }


# /* ============================================================
#    RESPONSIVE
#    ============================================================ */

# @media (max-width: 700px) {

#     .gradio-container {
#         padding:
#             25px 12px 35px !important;
#     }

#     .title {
#         font-size:
#             30px;
#     }

#     .subtitle {
#         font-size:
#             14px;
#     }

#     .badges {
#         flex-direction:
#             column;

#         gap:
#             8px;
#     }
# }

# """


# # ============================================================
# # GRADIO APPLICATION
# # ============================================================

# with gr.Blocks(
#     title="AI Grammar Correction",
#     css=css
# ) as demo:

#     # ========================================================
#     # HEADER
#     # ========================================================

#     gr.HTML(
#         """
#         <div class="header">

#             <div class="badges">

#                 <div class="model-badge">
#                     ✨ FINE-TUNED FLAN-T5 MODEL
#                 </div>

#                 <div class="backend-badge">
#                     <span class="green-dot"></span>
#                     Backend Ready
#                 </div>

#             </div>

#             <h1 class="title">
#                 AI Grammar Correction
#             </h1>

#             <div class="subtitle">
#                 AI-powered grammatical error correction using
#                 a fine-tuned FLAN-T5 transformer model.
#             </div>

#         </div>
#         """
#     )


#     # ========================================================
#     # INPUT CARD
#     # ========================================================

#     with gr.Group(elem_classes="input-card"):

#         input_text = gr.Textbox(
#             placeholder="Enter text with grammatical errors...",
#             lines=6,
#             show_label=False,
#             elem_id="input-text"
#         )

#         with gr.Row():

#             word_count = gr.Markdown(
#                 "Word count: 0",
#                 elem_classes="counter"
#             )

#             char_count = gr.Markdown(
#                 "Characters: 0",
#                 elem_classes="counter"
#             )

#             clear_btn = gr.Button(
#                 "🗑 Clear",
#                 elem_classes="clear-btn",
#                 scale=1
#             )

#             correct_btn = gr.Button(
#                 "✨  Correct Grammar",
#                 elem_classes="correct-btn",
#                 scale=2
#             )


#     # ========================================================
#     # RESULT CARD
#     # ========================================================

#     with gr.Group(elem_classes="result-card"):

#         with gr.Row():

#             gr.HTML(
#                 """
#                 <div class="result-title">
#                     <span class="check">✓</span>
#                     Correction Result
#                 </div>
#                 """
#             )

#             copy_btn = gr.Button(
#                 "📋 Copy corrected text",
#                 elem_classes="copy-btn",
#                 scale=0
#             )


#         with gr.Row():

#             # ------------------------------------------------
#             # ORIGINAL TEXT
#             # ------------------------------------------------

#             with gr.Column():

#                 gr.HTML(
#                     """
#                     <div class="result-label">
#                         ORIGINAL TEXT
#                     </div>
#                     """
#                 )

#                 original_output = gr.Textbox(
#                     show_label=False,
#                     interactive=False,
#                     lines=3,
#                     elem_id="original-text"
#                 )


#             # ------------------------------------------------
#             # CORRECTED TEXT
#             # ------------------------------------------------

#             with gr.Column():

#                 gr.HTML(
#                     """
#                     <div class="result-label corrected-label">
#                         CORRECTED TEXT
#                         <span style="
#                             float:right;
#                             color:#27cf9d;
#                         ">
#                             ★ AI Corrected
#                         </span>
#                     </div>
#                     """
#                 )

#                 corrected_output = gr.Textbox(
#                     show_label=False,
#                     interactive=False,
#                     lines=3,
#                     elem_id="corrected-text"
#                 )


#     # ========================================================
#     # EXAMPLES
#     # ========================================================

#     gr.HTML(
#         """
#         <div class="examples-card">

#             <div class="examples-title">
#                 ❔ Try an example sentence
#             </div>

#         </div>
#         """
#     )


#     with gr.Row():

#         example_1 = gr.Button(
#             '"She go to school yesterday." ↗',
#             elem_classes="example-btn"
#         )

#         example_2 = gr.Button(
#             '"He don\'t likes playing football." ↗',
#             elem_classes="example-btn"
#         )

#         example_3 = gr.Button(
#             '"I has a meeting tomorrow." ↗',
#             elem_classes="example-btn"
#         )


#     with gr.Row():

#         example_4 = gr.Button(
#             '"They was going to the market." ↗',
#             elem_classes="example-btn"
#         )

#         example_5 = gr.Button(
#             '"This are a very good book." ↗',
#             elem_classes="example-btn"
#         )


#     # ========================================================
#     # EVENTS
#     # ========================================================

#     # Word and character count
#     input_text.change(
#         fn=update_count,
#         inputs=input_text,
#         outputs=[
#             word_count,
#             char_count
#         ]
#     )


#     # Grammar correction
#     correct_btn.click(
#         fn=correct_grammar,
#         inputs=input_text,
#         outputs=[
#             original_output,
#             corrected_output
#         ]
#     )


#     # Clear
#     clear_btn.click(
#         fn=clear_all,
#         outputs=[
#             input_text,
#             original_output,
#             corrected_output,
#             word_count,
#             char_count
#         ]
#     )


#     # ========================================================
#     # EXAMPLE SENTENCES
#     # ========================================================

#     example_1.click(
#         fn=lambda: "She go to school yesterday.",
#         outputs=input_text
#     )

#     example_2.click(
#         fn=lambda: "He don't likes playing football.",
#         outputs=input_text
#     )

#     example_3.click(
#         fn=lambda: "I has a meeting tomorrow.",
#         outputs=input_text
#     )

#     example_4.click(
#         fn=lambda: "They was going to the market.",
#         outputs=input_text
#     )

#     example_5.click(
#         fn=lambda: "This are a very good book.",
#         outputs=input_text
#     )


# # ============================================================
# # LAUNCH APPLICATION


# # ============================================================

# if __name__ == "__main__":

#     demo.launch(
#         server_name="0.0.0.0",
#         server_port=7860,
#         show_error=True
#     )




from pathlib import Path

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "grammar-t5"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("AI GRAMMAR CORRECTION")
print("=" * 70)
print(f"Model : {MODEL_DIR}")
print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU   : {torch.cuda.get_device_name(0)}")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR)
)

print("Loading model...")

model = AutoModelForSeq2SeqLM.from_pretrained(
    str(MODEL_DIR)
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")
print("=" * 70)


# ============================================================
# MODEL INFERENCE
# ============================================================

def correct_grammar(text):
    if not text or not text.strip():
        return "", ""

    original = text.strip()

    # IMPORTANT:
    # Keep this prefix consistent with your training pipeline.
    prompt = f"Correct the grammar: {original}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=4,
            no_repeat_ngram_size=2,
            early_stopping=True
        )

    corrected = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    return original, corrected


# ============================================================
# COUNTERS
# ============================================================

def update_stats(text):
    if not text:
        return (
            "0",
            "0",
            "0"
        )

    words = len(text.split())
    chars = len(text)
    sentences = sum(
        1 for c in text
        if c in ".!?"
    )

    return (
        str(words),
        str(chars),
        str(max(sentences, 1))
    )


# ============================================================
# CLEAR
# ============================================================

def clear_all():
    return (
        "",
        "",
        "",
        "0",
        "0",
        "0"
    )


# ============================================================
# COPY BUTTON
# ============================================================

copy_js = """
async () => {
    const element = document.querySelector(
        '#corrected-text textarea'
    );

    if (element) {
        await navigator.clipboard.writeText(element.value);
    }
}
"""


# ============================================================
# CSS
# ============================================================

css = r"""

/* ============================================================
   GLOBAL
   ============================================================ */

body {
    margin: 0 !important;

    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(105, 78, 255, 0.14),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 90%,
            rgba(20, 180, 150, 0.09),
            transparent 30%
        ),
        #090b12 !important;

    color: #f5f7fb !important;

    font-family:
        Inter,
        ui-sans-serif,
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif !important;
}


/* ============================================================
   FULL WIDTH
   ============================================================ */

.gradio-container {
    width: 100% !important;
    max-width: 1320px !important;

    margin: 0 auto !important;

    padding:
        32px 32px 45px !important;

    box-sizing: border-box !important;
}


/* ============================================================
   HEADER
   ============================================================ */

.header {
    text-align: center;

    margin-bottom: 30px;
}

.badges {
    display: flex;

    justify-content: center;

    align-items: center;

    gap: 10px;

    margin-bottom: 18px;
}

.model-badge,
.backend-badge {

    display: inline-flex;

    align-items: center;

    gap: 7px;

    padding: 7px 13px;

    border-radius: 20px;

    font-size: 11px;

    font-weight: 700;
}

.model-badge {

    color: #b9b1ff;

    border:
        1px solid
        rgba(115, 86, 245, .4);

    background:
        rgba(93, 70, 210, .10);
}

.backend-badge {

    color: #e0e4ec;

    border:
        1px solid
        rgba(255,255,255,.08);

    background:
        rgba(255,255,255,.035);
}

.green-dot {

    width: 7px;
    height: 7px;

    border-radius: 50%;

    background: #22c55e;

    box-shadow:
        0 0 9px
        rgba(34,197,94,.8);
}

.title {

    margin: 0;

    font-size:
        clamp(32px, 4vw, 48px);

    font-weight: 800;

    letter-spacing: -1.5px;

    line-height: 1.05;

    background:
        linear-gradient(
            90deg,
            #ffffff,
            #cfd3ff
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}

.subtitle {

    margin-top: 12px;

    color: #8e96aa;

    font-size: 15px;
}


/* ============================================================
   MAIN INPUT CARD
   ============================================================ */

.input-card {

    background:
        rgba(16, 20, 31, .92);

    border:
        1px solid
        rgba(255,255,255,.08);

    border-radius:
        18px;

    padding:
        20px;

    margin-bottom:
        18px;

    box-shadow:
        0 18px 60px
        rgba(0,0,0,.25);
}


/* ============================================================
   TEXTAREA
   ============================================================ */

#input-text textarea {

    background:
        #0d111d !important;

    color:
        #edf0f7 !important;

    border:
        1px solid
        rgba(255,255,255,.08) !important;

    border-radius:
        12px !important;

    min-height:
        145px !important;

    height:
        145px !important;

    font-size:
        16px !important;

    line-height:
        1.65 !important;

    padding:
        18px !important;

    resize:
        vertical !important;

    box-shadow:
        inset 0 1px 0
        rgba(255,255,255,.02) !important;
}

#input-text textarea:focus {

    border-color:
        rgba(116, 88, 245, .65) !important;

    box-shadow:
        0 0 0 3px
        rgba(116,88,245,.08) !important;
}


/* ============================================================
   BOTTOM CONTROLS
   ============================================================ */

.controls {

    margin-top:
        12px !important;

    align-items:
        center !important;
}

.stat {

    background:
        transparent !important;

    border:
        none !important;

    padding:
        0 !important;

    color:
        #8991a5 !important;

    font-size:
        12px !important;
}


/* ============================================================
   CLEAR
   ============================================================ */

.clear-btn {

    background:
        transparent !important;

    border:
        1px solid
        rgba(255,255,255,.07) !important;

    color:
        #939aaa !important;

    border-radius:
        8px !important;

    font-size:
        12px !important;

    min-height:
        40px !important;
}


/* ============================================================
   CORRECT
   ============================================================ */

.correct-btn {

    background:
        linear-gradient(
            135deg,
            #7656f5,
            #6242e0
        ) !important;

    border:
        none !important;

    color:
        white !important;

    border-radius:
        9px !important;

    font-size:
        13px !important;

    font-weight:
        700 !important;

    min-height:
        40px !important;

    box-shadow:
        0 7px 25px
        rgba(102,73,230,.25) !important;

    transition:
        .2s ease !important;
}

.correct-btn:hover {

    transform:
        translateY(-1px);

    box-shadow:
        0 10px 30px
        rgba(102,73,230,.4) !important;
}


/* ============================================================
   RESULT CARD
   ============================================================ */

.result-card {

    background:
        rgba(16,20,31,.92);

    border:
        1px solid
        rgba(255,255,255,.08);

    border-radius:
        18px;

    padding:
        20px;

    margin-bottom:
        18px;
}


/* ============================================================
   RESULT HEADER
   ============================================================ */

.result-header {

    display:
        flex;

    justify-content:
        space-between;

    align-items:
        center;

    margin-bottom:
        16px;
}

.result-title {

    font-size:
        16px;

    font-weight:
        700;

    color:
        #f1f3f8;
}

.check {

    color:
        #28d7a0;

    margin-right:
        6px;
}


/* ============================================================
   RESULT COLUMNS
   ============================================================ */

.result-column {

    background:
        #0d111d;

    border:
        1px solid
        rgba(255,255,255,.07);

    border-radius:
        12px;

    padding:
        14px;

    min-height:
        130px;
}

.result-column.corrected {

    background:
        rgba(21,40,40,.58);

    border:
        1px solid
        rgba(38,207,159,.32);
}


/* ============================================================
   LABEL
   ============================================================ */

.result-label {

    display:
        flex;

    justify-content:
        space-between;

    align-items:
        center;

    font-size:
        10px;

    font-weight:
        800;

    letter-spacing:
        .7px;

    color:
        #7e879b;

    margin-bottom:
        8px;
}

.result-label.corrected-label {

    color:
        #27cf9d;
}

.ai-badge {

    font-size:
        9px;

    color:
        #27cf9d;

    font-weight:
        700;
}


/* ============================================================
   RESULT TEXT
   ============================================================ */

#original-text textarea,
#corrected-text textarea {

    border:
        none !important;

    background:
        transparent !important;

    padding:
        2px !important;

    min-height:
        100px !important;

    height:
        100px !important;

    color:
        #e9ecf3 !important;

    font-size:
        15px !important;

    line-height:
        1.65 !important;

    box-shadow:
        none !important;
}


/* ============================================================
   COPY BUTTON
   ============================================================ */

.copy-btn {

    background:
        #171d2a !important;

    border:
        1px solid
        rgba(255,255,255,.08) !important;

    color:
        #dce0e8 !important;

    border-radius:
        8px !important;

    min-height:
        36px !important;

    font-size:
        11px !important;

    font-weight:
        600 !important;
}


/* ============================================================
   STATISTICS
   ============================================================ */

.stats {

    margin-top:
        15px;
}

.stat-card {

    background:
        #0d111d;

    border:
        1px solid
        rgba(255,255,255,.06);

    border-radius:
        10px;

    padding:
        10px 13px;

    text-align:
        center;
}

.stat-number {

    color:
        #e9ebf4;

    font-size:
        17px;

    font-weight:
        750;
}

.stat-name {

    color:
        #737d92;

    font-size:
        9px;

    margin-top:
        2px;

    text-transform:
        uppercase;

    letter-spacing:
        .5px;
}


/* ============================================================
   EXAMPLES
   ============================================================ */

.examples-card {

    background:
        rgba(16,20,31,.92);

    border:
        1px solid
        rgba(255,255,255,.08);

    border-radius:
        18px;

    padding:
        18px 20px;
}

.examples-title {

    color:
        #929aaa;

    font-size:
        12px;

    font-weight:
        700;

    margin-bottom:
        12px;
}


/* ============================================================
   EXAMPLE BUTTONS
   ============================================================ */

.example-btn {

    background:
        #101622 !important;

    border:
        1px solid
        rgba(255,255,255,.07) !important;

    color:
        #cbd0db !important;

    border-radius:
        8px !important;

    font-size:
        11px !important;

    min-height:
        35px !important;

    transition:
        .15s ease !important;
}

.example-btn:hover {

    border-color:
        rgba(115,86,245,.45) !important;

    color:
        white !important;

    background:
        #151a29 !important;
}


/* ============================================================
   HIDE GRADIO LABELS
   ============================================================ */

#input-text label,
#original-text label,
#corrected-text label {

    display:
        none !important;
}


/* ============================================================
   MOBILE
   ============================================================ */

@media(max-width: 850px) {

    .gradio-container {

        padding:
            22px 14px 35px !important;
    }

    .title {

        font-size:
            32px;
    }

    .subtitle {

        font-size:
            13px;
    }

    .badges {

        flex-wrap:
            wrap;
    }

    .result-column {

        margin-bottom:
            10px;
    }
}

"""


# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(
    title="AI Grammar Correction",
    css=css
) as demo:

    # ========================================================
    # HEADER
    # ========================================================

    gr.HTML(
        """
        <div class="header">

            <div class="badges">

                <div class="model-badge">
                    ✨ FINE-TUNED FLAN-T5 MODEL
                </div>

                <div class="backend-badge">
                    <span class="green-dot"></span>
                    Backend Ready
                </div>

            </div>

            <h1 class="title">
                AI Grammar Correction
            </h1>

            <div class="subtitle">
                AI-powered grammatical error correction using
                a fine-tuned FLAN-T5 transformer model.
            </div>

        </div>
        """
    )


    # ========================================================
    # INPUT
    # ========================================================

    with gr.Group(elem_classes="input-card"):

        input_text = gr.Textbox(
            placeholder="Enter text with grammatical errors...",
            lines=5,
            show_label=False,
            elem_id="input-text"
        )

        with gr.Row(elem_classes="controls"):

            word_count = gr.Markdown(
                "Words: **0**",
                elem_classes="stat"
            )

            char_count = gr.Markdown(
                "Characters: **0**",
                elem_classes="stat"
            )

            sentence_count = gr.Markdown(
                "Sentences: **0**",
                elem_classes="stat"
            )

            clear_btn = gr.Button(
                "🗑 Clear",
                elem_classes="clear-btn",
                scale=1
            )

            correct_btn = gr.Button(
                "✨ Correct Grammar",
                elem_classes="correct-btn",
                scale=2
            )


    # ========================================================
    # RESULT
    # ========================================================

    with gr.Group(elem_classes="result-card"):

        with gr.Row(elem_classes="result-header"):

            gr.HTML(
                """
                <div class="result-title">
                    <span class="check">✓</span>
                    Correction Result
                </div>
                """
            )

            copy_btn = gr.Button(
                "📋 Copy corrected text",
                elem_classes="copy-btn",
                scale=0
            )


        # ----------------------------------------------------
        # SIDE-BY-SIDE RESULT
        # ----------------------------------------------------

        with gr.Row():

            # ORIGINAL
            with gr.Column(
                elem_classes="result-column"
            ):

                gr.HTML(
                    """
                    <div class="result-label">
                        <span>ORIGINAL TEXT</span>
                    </div>
                    """
                )

                original_output = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    lines=4,
                    elem_id="original-text"
                )


            # CORRECTED
            with gr.Column(
                elem_classes="result-column corrected"
            ):

                gr.HTML(
                    """
                    <div class="result-label corrected-label">
                        <span>CORRECTED TEXT</span>
                        <span class="ai-badge">
                            ★ AI CORRECTED
                        </span>
                    </div>
                    """
                )

                corrected_output = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    lines=4,
                    elem_id="corrected-text"
                )


        # ----------------------------------------------------
        # RESULT STATISTICS
        # ----------------------------------------------------

        with gr.Row(elem_classes="stats"):

            with gr.Column(
                elem_classes="stat-card"
            ):

                gr.HTML(
                    """
                    <div class="stat-number">
                        FLAN-T5
                    </div>

                    <div class="stat-name">
                        Model
                    </div>
                    """
                )

            with gr.Column(
                elem_classes="stat-card"
            ):

                device_name = (
                    "CUDA GPU"
                    if torch.cuda.is_available()
                    else "CPU"
                )

                gr.HTML(
                    f"""
                    <div class="stat-number">
                        {device_name}
                    </div>

                    <div class="stat-name">
                        Runtime
                    </div>
                    """
                )

            with gr.Column(
                elem_classes="stat-card"
            ):

                gr.HTML(
                    """
                    <div class="stat-number">
                        Local
                    </div>

                    <div class="stat-name">
                        Deployment
                    </div>
                    """
                )

            with gr.Column(
                elem_classes="stat-card"
            ):

                gr.HTML(
                    """
                    <div class="stat-number">
                        AI
                    </div>

                    <div class="stat-name">
                        Processing
                    </div>
                    """
                )


    # ========================================================
    # EXAMPLES
    # ========================================================

    with gr.Group(elem_classes="examples-card"):

        gr.HTML(
            """
            <div class="examples-title">
                💡 Try an example sentence
            </div>
            """
        )

        with gr.Row():

            example_1 = gr.Button(
                '"She go to school yesterday."',
                elem_classes="example-btn"
            )

            example_2 = gr.Button(
                '"He don\'t likes playing football."',
                elem_classes="example-btn"
            )

            example_3 = gr.Button(
                '"I has a meeting tomorrow."',
                elem_classes="example-btn"
            )

        with gr.Row():

            example_4 = gr.Button(
                '"They was going to the market."',
                elem_classes="example-btn"
            )

            example_5 = gr.Button(
                '"This are a very good book."',
                elem_classes="example-btn"
            )


    # ========================================================
    # EVENTS
    # ========================================================

    input_text.change(
        fn=update_stats,
        inputs=input_text,
        outputs=[
            word_count,
            char_count,
            sentence_count
        ]
    )


    correct_btn.click(
        fn=correct_grammar,
        inputs=input_text,
        outputs=[
            original_output,
            corrected_output
        ],
        show_progress="full"
    )


    clear_btn.click(
        fn=clear_all,
        outputs=[
            input_text,
            original_output,
            corrected_output,
            word_count,
            char_count,
            sentence_count
        ]
    )


    # ========================================================
    # EXAMPLES
    # ========================================================

    example_1.click(
        lambda: "She go to school yesterday.",
        outputs=input_text
    )

    example_2.click(
        lambda: "He don't likes playing football.",
        outputs=input_text
    )

    example_3.click(
        lambda: "I has a meeting tomorrow.",
        outputs=input_text
    )

    example_4.click(
        lambda: "They was going to the market.",
        outputs=input_text
    )

    example_5.click(
        lambda: "This are a very good book.",
        outputs=input_text
    )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )