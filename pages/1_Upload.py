import streamlit as st

from src import config, preprocessing, ui, views

ui.page_header(
    "Upload a word",
    "Upload a photo or scan of one handwritten word. You get a result from each decoder, "
    "a look at how the image was prepared, and an optional check against the real word.",
)

file = st.file_uploader(
    "Image of one handwritten word",
    type=["png", "jpg", "jpeg"],
    help=f"PNG, JPG or JPEG, up to {config.MAX_UPLOAD_MB} MB.",
    key="upload_file",
)

if file is None:
    ui.empty_state(
        "Tips for a good result",
        [
            "Photograph or scan **one word** at a time. Lines and full pages are not supported.",
            "Dark ink on light paper works best. Dark backgrounds are inverted automatically.",
            "A tight crop is not required. Empty margins are trimmed for you.",
            "Print, very small writing and heavy shadows lower accuracy.",
        ],
    )
    st.stop()

data = file.getvalue()
try:
    rgb = preprocessing.load_rgb(data)
except preprocessing.InputError as err:
    st.error(str(err), icon=":material/image_not_supported:")
    st.stop()

views.recognize_and_render(rgb, source="Upload", content_key=views.content_hash(data))
