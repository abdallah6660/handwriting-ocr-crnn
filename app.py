"""Entry point: page setup, theme, model loading, sidebar and navigation.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Handwriting OCR",
    page_icon=":material/edit_note:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import history, inference, ui  # noqa: E402  (must come after set_page_config)

ui.apply_theme()
ui.logo()
history.init()

try:
    engine = inference.get_engine()      # loaded once, shared by every page and session
except FileNotFoundError as err:
    ui.fatal(str(err))
except Exception as err:                 # wrong architecture, corrupted file, ...
    ui.fatal(
        "The checkpoint could not be loaded. Make sure best.pt was trained with the CRNN in src/model.py.\n\n"
        f"Details: {type(err).__name__}: {err}"
    )

navigation = st.navigation(
    [
        st.Page("pages/1_Upload.py", title="Upload", icon=":material/upload_file:", url_path="upload", default=True),
        st.Page("pages/2_Draw.py", title="Draw", icon=":material/draw:", url_path="draw"),
        st.Page("pages/3_History.py", title="History", icon=":material/history:", url_path="history"),
        st.Page("pages/4_Model_Info.py", title="Model info", icon=":material/neurology:", url_path="model"),
    ]
)
ui.render_sidebar(engine)
navigation.run()
