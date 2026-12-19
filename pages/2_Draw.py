import streamlit as st

from src import preprocessing, ui, views
from src.canvas import word_canvas

ui.page_header(
    "Draw a word",
    "Write one word with your mouse, finger or pen, then press Recognize. Large, clear strokes work best.",
)

value = word_canvas(key="word_canvas")
has_ink = bool(value) and value.get("strokes", 0) > 0
current_hash = views.content_hash(value["png"]) if has_ink else None

if st.button("Recognize word", type="primary", icon=":material/play_arrow:", disabled=not has_ink):
    try:
        st.session_state["draw_snapshot"] = {
            "rgb": preprocessing.decode_data_url(value["png"]),
            "hash": current_hash,
        }
    except preprocessing.InputError as err:
        st.error(str(err), icon=":material/draw:")
        st.stop()

snapshot = st.session_state.get("draw_snapshot")
if snapshot is None:
    ui.empty_state(
        "Tips for drawing",
        [
            "Write **one word** and fill most of the canvas height.",
            "Use a steady, medium-speed stroke. Cursive and print both work.",
            "Drawings differ from scanned handwriting (constant stroke width), so accuracy can be lower than on uploads.",
        ],
    )
    st.stop()

if not has_ink:
    st.caption("The canvas is empty. The result below is from your previous drawing.")
elif current_hash != snapshot["hash"]:
    st.info("The drawing changed. Press Recognize word to update the result.", icon=":material/edit:")

views.recognize_and_render(snapshot["rgb"], source="Draw", content_key=snapshot["hash"])
