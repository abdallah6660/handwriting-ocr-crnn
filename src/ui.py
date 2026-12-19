"""Theme, shared components, and the sidebar."""
from __future__ import annotations

import html
import inspect
from pathlib import Path

import streamlit as st

from . import config

_LOGO = Path(config.ROOT) / "assets" / "logo.svg"

# Newer Streamlit versions use width="stretch"; older ones use use_container_width=True.
STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #101821;
  --surface: #17222E;
  --surface-2: #1D2B3A;
  --line: #2A3B4D;
  --text: #E6EDF3;
  --muted: #8FA3B7;
  --accent: #6CB6FF;
  --ok: #4CC38A;
  --bad: #F0605D;
  --warn: #E8B04B;
  --radius: 12px;
  --mono: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}

.stApp, .stMarkdown, .stMarkdown p, label, button, input, textarea,
[data-testid="stMetric"] *:not([data-testid="stIconMaterial"]),
[data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]) {
  font-family: "IBM Plex Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
}
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
#MainMenu, footer, .stAppDeployButton, [data-testid="stAppDeployButton"] { visibility: hidden; }

/* page header */
.page-head h1 { font-size: 1.9rem; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 .25rem 0; padding: 0; }
.page-head p { color: var(--muted); font-size: 1.02rem; margin: 0 0 1.4rem 0; max-width: 62ch; line-height: 1.5; }
.section-title { font-size: 1.15rem; font-weight: 600; margin: 2rem 0 .2rem 0; }
.section-sub { color: var(--muted); font-size: .95rem; margin: 0 0 .8rem 0; max-width: 70ch; line-height: 1.5; }

/* bordered containers act as cards */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); border-color: var(--line); background: var(--surface); }

/* images get a hairline frame so white paper doesn't dissolve into the dark page */
[data-testid="stImage"] img { border: 1px solid var(--line); border-radius: 8px; }

/* prediction card */
.pred-label { color: var(--muted); font-size: .92rem; margin-bottom: .15rem; }
.pred-empty { color: var(--muted); font-size: 1.15rem; margin: .3rem 0 .6rem 0; }
[class*="st-key-predcard"] [data-testid="stCode"] pre { font-size: 2.1rem; line-height: 1.3; padding: .55rem 3rem .55rem .9rem; white-space: pre-wrap; word-break: break-all; }
[class*="st-key-predcard"] [data-testid="stCode"] code { font-size: 2.1rem; font-family: var(--mono); }

/* chips */
.chip { display: inline-flex; align-items: center; gap: .4rem; padding: .18rem .65rem; border-radius: 999px;
        border: 1px solid var(--line); background: var(--surface-2); color: var(--text); font-size: .82rem; line-height: 1.4; }
.chip .dot { width: .5rem; height: .5rem; border-radius: 50%; background: var(--muted); }
.chip.ok { border-color: rgba(76,195,138,.5); color: var(--ok); } .chip.ok .dot { background: var(--ok); }
.chip.bad { border-color: rgba(240,96,93,.5); color: var(--bad); } .chip.bad .dot { background: var(--bad); }
.chip.warn { border-color: rgba(232,176,75,.5); color: var(--warn); } .chip.warn .dot { background: var(--warn); }
.chip.accent { border-color: rgba(108,182,255,.5); color: var(--accent); } .chip.accent .dot { background: var(--accent); }

/* metric cards: keep long numbers like 10,831,760 on one line */
[data-testid="stMetricValue"] { font-size: 1.9rem; }
[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: nowrap; }

/* history cards */
.hist-meta { display: flex; align-items: center; justify-content: space-between; margin-bottom: .5rem; color: var(--muted); font-size: .85rem; }
.hist-line { display: flex; justify-content: space-between; align-items: baseline; gap: .6rem; margin-top: .45rem; }
.hist-line small { color: var(--muted); font-size: .8rem; white-space: nowrap; }
.hist-text { font-family: var(--mono); font-size: 1.25rem; word-break: break-all; }

/* character diff */
.diff { display: flex; gap: 10px; align-items: stretch; margin: .4rem 0 .6rem 0; overflow-x: auto; padding-bottom: 4px; }
.diff-labels { display: flex; flex-direction: column; justify-content: space-around; color: var(--muted); font-size: .82rem; padding-right: 4px; white-space: nowrap; }
.diff-cols { display: flex; gap: 4px; }
.dc { display: flex; flex-direction: column; align-items: center; min-width: 2.1rem; border-radius: 8px; border: 1px solid var(--line);
      font-family: var(--mono); font-size: 1.35rem; background: var(--surface-2); }
.dc span { padding: .22rem .1rem; width: 100%; text-align: center; min-height: 1.9rem; box-sizing: border-box; }
.dc span + span { border-top: 1px solid var(--line); }
.dc.match { border-color: rgba(76,195,138,.45); color: var(--ok); }
.dc.sub, .dc.del, .dc.ins { border-color: rgba(240,96,93,.65); background: rgba(240,96,93,.12); color: var(--bad); }
.dc.del span:nth-child(2), .dc.ins span:nth-child(1) { color: var(--muted); }
.legend { display: flex; gap: 1rem; flex-wrap: wrap; color: var(--muted); font-size: .82rem; }
.legend b { font-family: var(--mono); font-weight: 500; }

/* sidebar */
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.side-note { color: var(--muted); font-size: .85rem; line-height: 1.45; }

/* architecture flow on the Model Info page */
.flow { display: flex; flex-wrap: wrap; gap: .5rem; align-items: stretch; margin: .6rem 0 1rem 0; }
.flow .step { flex: 1 1 150px; border: 1px solid var(--line); background: var(--surface); border-radius: var(--radius); padding: .8rem .9rem; }
.flow .step b { display: block; font-weight: 600; margin-bottom: .2rem; }
.flow .step span { color: var(--muted); font-size: .88rem; line-height: 1.4; display: block; }
.flow .shape { font-family: var(--mono); color: var(--accent) !important; margin-top: .35rem; font-size: .8rem !important; }
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>{sub}', unsafe_allow_html=True)


def chip(text: str, kind: str = "neutral", dot: bool = True) -> str:
    dot_html = '<span class="dot"></span>' if dot else ""
    return f'<span class="chip {kind}">{dot_html}{html.escape(text)}</span>'


def prediction_card(label: str, text: str, *, key: str, chips: str = "") -> None:
    """A card with the prediction in large type. The code block has a built-in copy button (hover it)."""
    with st.container(border=True, key=f"predcard_{key}"):
        st.markdown(f'<div class="pred-label">{html.escape(label)}</div>', unsafe_allow_html=True)
        if text:
            st.code(text, language=None)
        else:
            st.markdown('<div class="pred-empty">No characters recognized</div>', unsafe_allow_html=True)
        if chips:
            st.markdown(chips, unsafe_allow_html=True)


def _cell(char: str) -> str:
    if char == "":
        return "–"
    if char == " ":
        return "␣"
    return html.escape(char)


def diff_html(ops: list[tuple[str, str, str]]) -> str:
    """Two-row, column-aligned view: the actual word on top, the prediction below."""
    if not ops:
        return '<div class="side-note">Nothing to compare.</div>'
    cols = "".join(
        f'<div class="dc {op}"><span>{_cell(t)}</span><span>{_cell(p)}</span></div>' for op, t, p in ops
    )
    return (
        '<div class="diff"><div class="diff-labels"><span>Actual</span><span>Predicted</span></div>'
        f'<div class="diff-cols">{cols}</div></div>'
    )


def diff_legend() -> str:
    return (
        '<div class="legend"><span><b style="color:#4CC38A">a</b> correct</span>'
        '<span><b style="color:#F0605D">a / b</b> wrong character</span>'
        '<span><b style="color:#F0605D">a / –</b> missed by the model</span>'
        '<span><b style="color:#F0605D">– / b</b> extra character</span></div>'
    )


def empty_state(title: str, lines: list[str]) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        for line in lines:
            st.markdown(f"- {line}")


def fatal(message: str) -> None:
    st.error(message, icon=":material/error:")
    st.stop()


def render_sidebar(engine) -> None:
    """Sidebar content that sits under the page navigation: runtime status and recognition settings."""
    with st.sidebar:
        st.markdown("##### Runtime")
        on_gpu = engine.device.type == "cuda"
        st.markdown(chip(engine.device_label, "ok" if on_gpu else "neutral"), unsafe_allow_html=True)
        epoch = engine.meta.get("epoch")
        loaded = f"{engine.meta.get('file', 'best.pt')}" + (f", epoch {epoch}" if epoch else "")
        st.markdown(chip(f"Model loaded: {loaded}", "accent"), unsafe_allow_html=True)

        st.markdown("##### Recognition settings")
        st.toggle(
            "Crop to the handwriting",
            value=True,
            key="opt_autocrop",
            help="Trims empty margins around the ink before resizing. Keep this on for photos, scans and drawings; "
                 "turn it off only for images that are already tightly cropped to the word.",
        )
        st.slider(
            "Beam width",
            min_value=2, max_value=10, value=config.BEAM_WIDTH, key="opt_beam",
            help=f"How many candidate spellings beam search keeps. The reported test results use {config.BEAM_WIDTH}.",
        )
        st.markdown(
            '<p class="side-note">The model reads <b>one word per image</b>. It is not a full-page or line OCR.</p>',
            unsafe_allow_html=True,
        )


def logo() -> None:
    if _LOGO.is_file():
        st.logo(str(_LOGO), size="large")
