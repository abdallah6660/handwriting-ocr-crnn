import html

import streamlit as st

from src import history, metrics, ui, views

ui.page_header(
    "History",
    "Predictions from this session. Open one to see the full details or to check it against the real word. "
    "History is cleared when you close or refresh the tab.",
)


@st.dialog("Prediction details", width="large")
def show_details(entry_id: str) -> None:
    entry = history.get(entry_id)
    if entry is None:
        st.info("This entry is no longer in the history.")
        return
    st.markdown(
        ui.chip(entry["source"], "accent") + " " + ui.chip(entry["time"], "neutral", dot=False),
        unsafe_allow_html=True,
    )
    a, b = st.columns(2, gap="medium")
    with a:
        st.image(entry["original_png"], **ui.STRETCH)
        st.caption("Original image")
    with b:
        st.image(entry["model_png"], **ui.STRETCH)
        st.caption("Model input (what the network received)")
    c, d = st.columns(2, gap="medium")
    with c:
        ui.prediction_card("Greedy decoding", entry["greedy"], key="greedy")
    with d:
        ui.prediction_card(f"Beam search (width {entry['beam_width']})", entry["beam"], key="beam")
    views.render_evaluation(entry, key_prefix="dialog")


items = history.entries()
if not items:
    ui.empty_state(
        "Nothing here yet",
        ["Recognize a word on the Upload or Draw page and it will appear here."],
    )
    left, right, _ = st.columns([1, 1, 4])
    left.page_link("pages/1_Upload.py", label="Upload a word", icon=":material/upload_file:")
    right.page_link("pages/2_Draw.py", label="Draw a word", icon=":material/draw:")
    st.stop()

bar_left, bar_right = st.columns([4, 1], vertical_alignment="center")
with bar_left:
    choice = st.radio("Show", ["All", "Upload", "Draw"], horizontal=True, label_visibility="collapsed", key="hist_filter")
with bar_right:
    with st.popover("Clear history", icon=":material/delete:"):
        st.write("Delete all predictions from this session?")
        if st.button("Yes, delete everything", type="primary"):
            history.clear()
            st.rerun()

shown = [e for e in items if choice == "All" or e["source"] == choice]
st.caption(f"Showing {len(shown)} of {len(items)}")
if not shown:
    st.info(f"No predictions from {choice.lower()} yet.")
    st.stop()

COLS = 3
for start in range(0, len(shown), COLS):
    row = st.columns(COLS, gap="medium")
    for col, entry in zip(row, shown[start:start + COLS]):
        with col, st.container(border=True):
            st.markdown(
                f'<div class="hist-meta"><span>{html.escape(entry["source"])}</span><span>{entry["time"]}</span></div>',
                unsafe_allow_html=True,
            )
            st.image(entry["original_png"], **ui.STRETCH)
            for label, text in (("Greedy", entry["greedy"]), ("Beam", entry["beam"])):
                shown_text = html.escape(text) if text else "–"
                st.markdown(
                    f'<div class="hist-line"><span class="hist-text">{shown_text}</span><small>{label}</small></div>',
                    unsafe_allow_html=True,
                )
            if entry.get("truth"):
                ev = metrics.evaluate(entry["beam"], entry["truth"], entry.get("ignore_case", False))
                status = ui.chip("Beam: exact match", "ok") if ev.exact else ui.chip(f"Beam: CER {ev.cer * 100:.0f}%", "bad")
            else:
                status = ui.chip("Not checked yet", "neutral")
            st.markdown(f'<div style="margin:.6rem 0 .7rem 0">{status}</div>', unsafe_allow_html=True)
            if st.button("Open", key=f"open_{entry['id']}", icon=":material/open_in_full:", **ui.STRETCH):
                show_details(entry["id"])
