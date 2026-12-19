import streamlit as st

from src import config, inference, ui
from src.charset import NUM_CLASSES

engine = inference.get_engine()
R = config.REPORTED

ui.page_header(
    "Model information",
    "A convolutional-recurrent network (CRNN) trained with CTC loss on the IAM Handwriting Word Dataset.",
)

st.warning(
    "**This is a word-level OCR model, not a full-page OCR system.** It recognizes one handwritten word per image. "
    "Lines, paragraphs and whole pages need to be cut into single words first.",
    icon=":material/info:",
)

cols = st.columns(4, gap="medium")
cards = [
    ("Parameters", f"{R['parameters']:,}", "All trainable"),
    ("Best validation CER", f"{R['val_cer']:.2f}%", "Greedy decoding"),
    ("Test CER", f"{R['test_cer_beam']:.2f}%", "Beam search"),
    ("Test WER", f"{R['test_wer_beam']:.2f}%", "Beam search"),
]
for col, (label, value, note) in zip(cols, cards):
    with col, st.container(border=True):
        st.metric(label, value)
        st.caption(note)
st.caption(
    "CER and WER are error rates, so lower is better. Test results were measured on the held-out IAM test split "
    f"with beam width {config.BEAM_WIDTH} and no language model."
)

ui.section("Architecture", "An image goes in as a strip of pixels and comes out as one probability distribution per horizontal position.")
st.markdown(
    f"""
<div class="flow">
  <div class="step"><b>Input</b><span>Grayscale word image</span><span class="shape">1 × {config.IMG_HEIGHT} × {config.IMG_WIDTH}</span></div>
  <div class="step"><b>CNN feature extractor</b><span>4 blocks, 10 Conv + BatchNorm + ReLU layers. Pooling shrinks the height to 1 but keeps the width.</span><span class="shape">512 × 1 × {config.IMG_WIDTH // 4}</span></div>
  <div class="step"><b>Bidirectional LSTM</b><span>2 layers, {config.RNN_HIDDEN} hidden units per direction, reads left to right and right to left.</span><span class="shape">{config.IMG_WIDTH // 4} steps × {config.RNN_HIDDEN * 2}</span></div>
  <div class="step"><b>Linear + log-softmax</b><span>Scores for {NUM_CLASSES - 1} characters plus the CTC blank.</span><span class="shape">{config.IMG_WIDTH // 4} × {NUM_CLASSES}</span></div>
  <div class="step"><b>CTC decoding</b><span>Greedy or beam search turns the scores into text.</span><span class="shape">"hello"</span></div>
</div>
""",
    unsafe_allow_html=True,
)

w = config.IMG_WIDTH
st.table({
    "CNN block": ["1", "2", "3", "4"],
    "Conv layers": ["2", "2", "3", "3"],
    "Channels": ["64", "128", "256", "512"],
    "Pooling": ["2 × 2", "2 × 2", "2 × 1", "4 × 1"],
    "Output (H × W)": [f"16 × {w // 2}", f"8 × {w // 4}", f"4 × {w // 4}", f"1 × {w // 4}"],
})

ui.section("CTC decoding", "CTC lets the model read without knowing where each letter sits in the image. The app shows both decoders side by side.")
a, b = st.columns(2, gap="medium")
with a, st.container(border=True):
    st.markdown("**Greedy**")
    st.write("Picks the most likely symbol at every step, merges repeats and removes blanks. Very fast, but it can only follow one path.")
with b, st.container(border=True):
    st.markdown("**Beam search**")
    st.write(f"Keeps the best {config.BEAM_WIDTH} partial spellings at each step (adjustable in the sidebar). Slightly slower and usually more accurate. There is no language model, so it can still output non-words.")

ui.section("Data and training")
c, d = st.columns(2, gap="medium")
with c, st.container(border=True):
    st.markdown("**Dataset**")
    st.write(
        "IAM Handwriting Word Dataset: cropped images of single words from handwritten English forms. "
        f"The model uses {NUM_CLASSES - 1} characters (letters, digits and common punctuation) plus the blank symbol."
    )
with d, st.container(border=True):
    st.markdown("**Checkpoint in use**")
    epoch = engine.meta.get("epoch")
    st.write(
        f"`{engine.meta.get('file')}` · " + (f"saved at epoch {epoch} · " if epoch else "")
        + f"{engine.num_parameters:,} parameters · running on {engine.device_label}."
    )

ui.section("Good to know")
st.markdown(
    f"""
- Words that are wider than about {config.MAX_ASPECT_RATIO:.0f}:1 after cropping are cut off at the right edge.
- Drawings made with a mouse have a constant stroke width, unlike scanned handwriting, so accuracy on them is usually lower.
- Only the {NUM_CLASSES - 1} training characters can be predicted. Accented letters and symbols outside that set are never produced.
- Without a language model, a hard-to-read word may come out as a plausible-looking non-word.
"""
)
