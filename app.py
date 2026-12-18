"""Bipin - Real-Time Live Stream Profanity & Blacklist Filter (Streamlit UI).

Run with::

    streamlit run app.py

Look and layout follow ``bipin-prototype/`` (an "audio instrument" console):

* Top bar: wordmark, input mode switch (Upload File / Record Audio / Live Mic),
  "Word List" (word lists drawer) and "Advanced Settings" (technical settings).
* Chassis: language + censor effect, the input for the active mode, and the
  Process Audio / Stop buttons, then one monitor screen with the result.

All speech recognition runs locally with Faster-Whisper; no external ASR API.
Vosk is not offered (no official Indonesian model); VoskEngine stays in core/.
All audio work happens in :class:`core.pipeline.CensorPipeline`, the same engine the
CLI uses. Live Mic runs it on a background :class:`core.pipeline.LiveRunner`.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
import streamlit as st

from core.asr_engines import ASREngine, EngineStatus, FasterWhisperEngine
from core.audio_sources import DeviceInputSource, FileSimulatorSource, ffmpeg_available
from core.buffer import DEFAULT_DELAY, DEFAULT_PADDING, MAX_DELAY, MIN_DELAY
from core.matchers import (CUSTOM_CATEGORY, MATCHERS, collect_terms, collect_whitelist, load_kamus,
                           normalize, save_kamus, set_custom_blacklist, set_whitelist)
from core.pipeline import CENSORED, LISTENING, SPEECH, STANDBY, CensorPipeline, LiveRunner
from core.vad import SileroVAD
from utils.audio_metrics import to_wav_bytes, waveform_comparison

st.set_page_config(page_title="Bipin", layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
MODES = {"file": ":material/upload: Upload File", "record": ":material/mic: Record Audio",
         "live": ":material/sensors: Live Mic"}
LANGS = {"Indonesian": "id", "English": "en", "Mixed": "auto"}
SENSOR = {"Beep 1000 Hz": "beep", "Mute": "mute"}
STATUS_TEXT = {STANDBY: "Standby", LISTENING: "Listening", SPEECH: "Speech Detected",
               CENSORED: "Censored"}
MATCHER_LABELS = {"Exact": "Exact", "Fuzzy": "Fuzzy", "Phonetic": "Phonetic"}
MATCHER_HELP = {"Exact": "The word must match exactly.", "Fuzzy": "Similar spellings are censored too.",
                "Phonetic": "Similar-sounding words are censored too."}
ACCURACY = {"Fast (tiny)": "tiny", "Accurate (base)": "base"}
SPEED = {"Fast Process": False, "Real-time": True}
CATEGORY_LABELS = {"id_umum": "Indonesian (general)", "id_daerah": "Regional languages",
                   "en_gaming": "English & gaming slang", "hate_speech": "Hate speech",
                   "slang_ekspresi_ringan": "Light slang (anjir, anjay, etc.)"}
FILE_TYPES = ["wav", "mp3", "m4a", "mp4", "mov", "mkv", "webm"]
LIVE_HISTORY_S = 30.0
DEFAULT_MIC = -1                     # "system default" entry in the mic list

# --------------------------------------------------------------------------- #
# Theme (light = warm studio aluminum, dark = graphite studio)
# --------------------------------------------------------------------------- #
LIGHT = {
    "canvas": "#EFECE5", "chassis": "#FAF8F4", "well": "#E7E3DA", "white": "#FFFFFF",
    "mon_bg": "#F3F0EA", "mon_canvas": "#EAE6DD", "line": "rgba(24,23,20,0.10)",
    "line_strong": "rgba(24,23,20,0.20)", "ink": "#181714", "ink2": "#55514A",
    "muted": "#757067", "btn": "#181714", "btn_hover": "#2C2A25", "btn_ink": "#FAF8F4",
    "orange": "#E5481E", "blue": "#2563EB", "green": "#16A34A", "amber": "#D97706",
    "red": "#FF453A", "red_ink": "#D92D20",
    "shadow": "0 10px 28px rgba(24,23,20,0.06), 0 1px 2px rgba(24,23,20,0.04)",
    "pop_shadow": "0 16px 36px rgba(24,23,20,0.14)",
}
DARK = {
    "canvas": "#121214", "chassis": "#19191C", "well": "#232327", "white": "#1E1E22",
    "mon_bg": "#141417", "mon_canvas": "#0E0E10", "line": "rgba(237,237,237,0.09)",
    "line_strong": "rgba(237,237,237,0.18)", "ink": "#F0EFEA", "ink2": "#A4A4AC",
    "muted": "#85858E", "btn": "#F0EFEA", "btn_hover": "#FFFFFF", "btn_ink": "#121214",
    "orange": "#FF5526", "blue": "#6AA9FF", "green": "#38D389", "amber": "#E59B23",
    "red": "#FF453A", "red_ink": "#FF6B61",
    "shadow": "0 12px 32px rgba(0,0,0,0.35)", "pop_shadow": "0 18px 42px rgba(0,0,0,0.55)",
}
P = DARK if getattr(st.context.theme, "type", None) == "dark" else LIGHT
STATUS_COLOR = {STANDBY: P["muted"], LISTENING: P["green"], SPEECH: P["amber"],
                CENSORED: P["orange"]}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root {
  --bg-canvas: %(canvas)s; --bg-chassis: %(chassis)s; --bg-well: %(well)s; --bg-white: %(white)s;
  --mon-bg: %(mon_bg)s; --mon-canvas: %(mon_canvas)s; --line: %(line)s;
  --line-strong: %(line_strong)s; --ink: %(ink)s; --ink2: %(ink2)s; --muted: %(muted)s;
  --btn: %(btn)s; --btn-hover: %(btn_hover)s; --btn-ink: %(btn_ink)s; --orange: %(orange)s;
  --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp li, .stApp button p,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="select"] div {
  font-family: var(--sans); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { max-width: 1040px; padding: 2.2rem 1.5rem 3rem; }
[data-testid="stMarkdownContainer"]:has(.bp-raw) { margin-bottom: 0 !important; }

.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%%; flex-shrink: 0; }

/* ---- Top bar ---- */
.brand-title { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.1;
  color: var(--ink); margin: 0; }
.brand-sub { font-size: 13px; color: var(--ink2); margin-top: 2px; }
.st-key-mode [data-testid="stButtonGroup"] { justify-content: center; }

/* ---- Segmented controls: recessed well, raised white active ---- */
[data-testid="stButtonGroup"] > div { background: var(--bg-well); border: 1px solid var(--line);
  border-radius: 9px; padding: 2px; gap: 2px; width: fit-content; flex-wrap: nowrap; }
[data-testid="stButtonGroup"] button { background: transparent !important; border: 1px solid transparent !important;
  border-radius: 7px !important; color: var(--ink2) !important; min-height: 28px; padding: 0 10px;
  box-shadow: none !important; }
[data-testid="stButtonGroup"] button p { font-size: 12.5px; font-weight: 500; }
[data-testid="stButtonGroup"] button:hover { color: var(--ink) !important; }
[data-testid="stButtonGroup"] button[data-testid$="Active"] { background: var(--bg-white) !important;
  border-color: var(--line) !important; color: var(--ink) !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.08) !important; }
.st-key-mode [data-testid="stButtonGroup"] button { min-height: 34px; padding: 0 14px; }
.st-key-mode [data-testid="stButtonGroup"] button p { font-size: 13.5px; }

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > div > button,
[data-testid="stFormSubmitButton"] > button {
  background: var(--bg-white); border: 1px solid var(--line-strong); border-radius: 8px;
  color: var(--ink); box-shadow: none; min-height: 38px; }
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stPopover"] > div > button:hover { background: var(--bg-well); border-color: var(--line-strong);
  color: var(--ink); }
.stButton > button p, .stDownloadButton > button p, [data-testid="stPopover"] button p {
  font-size: 13px; font-weight: 500; }
.stButton > button[kind="primary"] { background: var(--btn); border-color: var(--btn); color: var(--btn-ink); }
.stButton > button[kind="primary"]:hover { background: var(--btn-hover); border-color: var(--btn-hover);
  color: var(--btn-ink); }
.stButton > button[kind="primary"] p { font-weight: 600; font-size: 14px; }
.stButton > button:disabled { opacity: 0.45; }
.stButton > button[kind="primary"]:disabled { background: var(--bg-well); border-color: var(--line);
  color: var(--muted); opacity: 1; }
.stButton > button[kind="tertiary"] { background: transparent; border: none; min-height: 28px; }
.st-key-run_go button, .st-key-run_stop button { min-height: 58px; padding: 0 20px; }

/* ---- Chassis ---- */
.st-key-chassis { background: var(--bg-chassis); border: 1px solid var(--line-strong);
  border-radius: 16px; box-shadow: %(shadow)s; padding: 16px 20px 18px; gap: 14px;
  margin-top: 10px; }
.st-key-deck { border-bottom: 1px solid var(--line); padding-bottom: 14px; gap: 14px; }
.ctrl-label { font-size: 12px; font-weight: 500; color: var(--ink2); white-space: nowrap;
  line-height: 32px; }
.deck-status { display: flex; align-items: center; gap: 8px; justify-content: flex-end;
  font-size: 12.5px; color: var(--ink2); line-height: 32px; }
.input-note { font-size: 12px; color: var(--muted); margin-top: 6px; }

[data-testid="stFileUploaderDropzone"] { background: var(--bg-white);
  border: 1px dashed var(--line-strong); border-radius: 12px; min-height: 58px; padding: 10px 14px; }
[data-testid="stAudioInput"] > div { background: var(--bg-white); border: 1px solid var(--line);
  border-radius: 12px; }
.stSelectbox [data-baseweb="select"] > div, .stTextInput input { background: var(--bg-chassis);
  border-color: var(--line); }
[data-testid="stProgress"] > div > div { background: var(--line); }

/* ---- Monitor screen ---- */
[class*="st-key-monitor"] { background: var(--mon-bg); border: 1px solid var(--line);
  border-radius: 12px; padding: 14px 16px; gap: 12px; }
.mon-top { display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding-bottom: 10px; border-bottom: 1px solid var(--line); min-height: 40px; }
.mon-badge { display: inline-flex; align-items: center; gap: 8px; font-size: 13.5px;
  font-weight: 500; color: var(--ink); }
.mon-metrics { display: flex; gap: 14px; flex-wrap: wrap; font-family: var(--mono);
  font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.mon-metrics b { color: var(--ink); font-weight: 500; }
.mon-canvas { background: var(--mon-canvas); border: 1px solid var(--line); border-radius: 8px; }
.standby { min-height: 190px; display: flex; flex-direction: column; align-items: center;
  justify-content: center; text-align: center; gap: 8px; padding: 24px 16px; }
.standby-title { font-size: 14px; font-weight: 500; color: var(--ink); }
.standby-sub { font-size: 12.5px; color: var(--muted); max-width: 460px; }
.track-label { display: flex; align-items: center; gap: 7px; font-size: 12.5px; font-weight: 500;
  color: var(--ink); margin-bottom: 4px; }
.track-label span { color: var(--muted); font-weight: 400; }
.legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); align-items: center; }
.legend i { display: inline-flex; align-items: center; gap: 5px; font-style: normal; }
.st-key-monitor_dl { display: flex; justify-content: flex-end; }

/* ---- Live transcript ---- */
.transcript { min-height: 150px; max-height: 240px; overflow-y: auto; display: flex;
  flex-direction: column-reverse; padding: 14px 16px; font-size: 17px; line-height: 1.7;
  color: var(--ink); }
.transcript .w-partial { color: var(--muted); }
.transcript .w-hit { color: %(red_ink)s; background: rgba(255, 69, 58, 0.12);
  border: 1px solid rgba(255, 69, 58, 0.30); border-radius: 5px;
  padding: 0 5px; font-weight: 500; cursor: help; }
.transcript span[title] { cursor: help; }
.transcript.full { display: block; min-height: 0; max-height: 220px; font-size: 15px;
  line-height: 1.8; }
.transcript .empty { color: var(--muted); font-size: 13.5px; }

/* ---- Expanders, tables, cards ---- */
[data-testid="stExpander"] details { background: var(--bg-white); border: 1px solid var(--line);
  border-radius: 12px; }
[data-testid="stExpander"] summary p { font-size: 13.5px; font-weight: 500; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.bp-card { background: var(--bg-chassis); border: 1px solid var(--line); border-radius: 10px;
  padding: 12px 14px; }
.bp-card .k { font-size: 12px; color: var(--muted); }
.bp-card .v { font-size: 24px; font-weight: 600; margin-top: 2px; color: var(--ink);
  font-family: var(--mono); font-variant-numeric: tabular-nums; }
.bp-card .u { font-size: 12px; font-weight: 400; color: var(--muted); margin-left: 4px; }
.bp-card .s { font-size: 12px; color: var(--muted); margin-top: 2px; }
.helper { font-size: 12px; color: var(--muted); line-height: 1.4; }
.helper b { color: var(--ink); font-weight: 500; }
.field-label { font-size: 12px; font-weight: 500; color: var(--ink2); margin: 2px 0 -6px; }

/* ---- Popover (Advanced Settings) ---- */
[data-testid="stPopoverBody"] { background: var(--bg-white) !important;
  border: 1px solid var(--line-strong); border-radius: 14px; box-shadow: %(pop_shadow)s;
  width: 600px; max-width: calc(100vw - 32px); padding: 20px 22px !important; overflow: hidden; }
/* One flat surface: no inner panel with a second background. */
[data-testid="stPopoverBody"] * { box-sizing: border-box; }
[data-testid="stPopoverBody"] > div, [data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] {
  background: transparent !important; }
.st-key-adv_l, .st-key-adv_r { gap: 8px; }
.adv-label { display: flex; justify-content: space-between; align-items: baseline;
  font-size: 12px; font-weight: 500; color: var(--ink2); margin-top: 6px; }
.adv-label .mono { font-size: 12px; color: var(--ink); }
.adv-status { display: flex; gap: 8px; align-items: flex-start; font-size: 12px;
  color: var(--ink2); line-height: 1.45; }
.adv-status .dot { margin-top: 5px; }
[data-testid="stPopoverBody"] .helper { margin-top: -2px; }
/* Full-width segmented groups, buttons share the width equally. */
[data-testid="stPopoverBody"] [data-testid="stButtonGroup"],
[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] > div { width: 100%% !important; }
[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button { flex: 1 1 0; }
[data-testid="stPopoverBody"] .stSelectbox [data-baseweb="select"] > div { min-height: 36px; }
/* Thin sliders: value is shown in the heading, so hide the floating number and min/max. */
[data-testid="stPopoverBody"] .stSlider { padding: 0 6px; }
[data-testid="stPopoverBody"] [data-testid="stSliderThumbValue"],
[data-testid="stPopoverBody"] [data-testid="stSliderTickBar"] { display: none; }
[data-testid="stPopoverBody"] .stSlider [role="slider"] { width: 14px; height: 14px; }

/* ---- Word lists as a right-side drawer ---- */
div[role="dialog"]:has(.st-key-drawer) { position: fixed; top: 0; right: 0; bottom: 0;
  margin: 0; height: 100vh; max-height: 100vh; width: min(400px, 100vw); border-radius: 0;
  background: var(--bg-chassis); border-left: 1px solid var(--line-strong); }
.st-key-drawer [data-testid="stCheckbox"] { background: var(--bg-white); border: 1px solid var(--line);
  border-radius: 8px; padding: 6px 10px; }
.word-row { font-size: 13px; color: var(--ink); line-height: 2; }
.drawer-foot { border-top: 1px solid var(--line); padding-top: 12px; font-size: 12.5px;
  color: var(--ink2); }
.drawer-foot b { color: var(--ink); }
</style>
"""
st.markdown(CSS % P, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached heavy resources (loaded only when selected)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading Whisper model...")
def load_whisper(size: str) -> FasterWhisperEngine:
    """One Whisper model per size, shared by every session; language is per call."""
    return FasterWhisperEngine(model_size=size, compute_type="int8", device="cpu", language=None)


@st.cache_resource(show_spinner="Loading voice detector...")
def load_vad() -> SileroVAD:
    return SileroVAD()


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def raw(where, text: str) -> None:
    """Markdown with HTML, no extra bottom gap."""
    where.markdown(f'<div class="bp-raw">{text}</div>', unsafe_allow_html=True)


def dot(color: str) -> str:
    return f'<span class="dot" style="background:{color}"></span>'


def card(label: str, value: str, unit: str, sub: str) -> str:
    return (f'<div class="bp-card"><div class="k">{label}</div>'
            f'<div class="v">{value}<span class="u">{unit}</span></div>'
            f'<div class="s">{sub}</div></div>')


def init_state() -> None:
    defaults = {"kamus": load_kamus(), "results": {}, "runner": None, "live_active": False,
                "live_error": None}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


init_state()


@dataclass
class Settings:
    engine: ASREngine
    engine_status: EngineStatus
    engine_label: str
    matcher: str
    threshold: float
    delay: float
    realtime: bool
    lang: str
    mode: str
    terms: list[str]
    whitelist: list[str]
    input_mode: str
    upload: Optional[object] = None
    mic: Optional[int] = None

    @property
    def spec(self) -> str:
        m = self.matcher if self.matcher == "Exact" else f"{self.matcher} {self.threshold:.0f}%"
        return f"{self.engine_label} · {m} · {self.delay:.1f}s"


# --------------------------------------------------------------------------- #
# Word lists drawer (Categories / Blacklist / Whitelist)
# --------------------------------------------------------------------------- #
def _toggle_category(key: str) -> None:
    kamus = st.session_state.kamus
    kamus["categories"][key]["enabled"] = bool(st.session_state[f"cat_{key}"])
    save_kamus(kamus)


def _save_custom(words: list[str]) -> None:
    set_custom_blacklist(words)
    st.session_state.kamus = load_kamus()


def _save_whitelist(words: list[str]) -> None:
    set_whitelist(words)
    st.session_state.kamus = load_kamus()


def _remove(word: str, words: list[str], save: Callable[[list[str]], None]) -> None:
    save([w for w in words if w != word])


def word_list(prefix: str, words: list[str], save: Callable[[list[str]], None],
              placeholder: str) -> None:
    with st.form(f"add_{prefix}", clear_on_submit=True, border=False):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom", gap="small")
        new_word = c1.text_input("Add word", placeholder=placeholder, key=f"new_{prefix}",
                                 label_visibility="collapsed")
        if c2.form_submit_button("Add", width="stretch") and normalize(new_word):
            save(words + [new_word])
            st.rerun(scope="fragment")
    if not words:
        raw(st, '<div class="helper">No words yet.</div>')
        return
    with st.container(height=min(38 * len(words) + 8, 320), border=False):
        for word in words:
            a, b = st.columns([6, 1], vertical_alignment="center")
            raw(a, f'<div class="word-row">{html.escape(word)}</div>')
            b.button(":material/close:", key=f"rm_{prefix}_{word}", type="tertiary",
                     help=f"Remove {word}", on_click=_remove, args=(word, words, save))


@st.dialog("Word List", width="small")
def word_drawer() -> None:
    with st.container(key="drawer"):
        raw(st, '<div class="helper">Manage profanity categories, the custom blacklist, '
                'and the safe-word whitelist.</div>')
        kamus = st.session_state.kamus
        cats = kamus.get("categories", {})
        custom = cats.get(CUSTOM_CATEGORY, {}).get("words", [])
        safe = collect_whitelist(kamus)
        t_cat, t_black, t_white = st.tabs(["Categories", f"Blacklist · {len(custom)}",
                                           f"Whitelist · {len(safe)}"])
        with t_cat:
            for key, cat in cats.items():
                if key == CUSTOM_CATEGORY:
                    continue
                st.checkbox(f'{CATEGORY_LABELS.get(key, cat.get("label", key))}  ·  {len(cat.get("words", []))}',
                            value=cat.get("enabled", True), key=f"cat_{key}",
                            on_change=_toggle_category, args=(key,))
        with t_black:
            raw(st, '<div class="helper">Words or brand names that must always be censored.</div>')
            word_list("bl", custom, _save_custom, "e.g. competitor")
        with t_white:
            raw(st, '<div class="helper">Safe words that are never censored.</div>')
            word_list("wl", safe, _save_whitelist, "e.g. anjing laut")
        raw(st, f'<div class="drawer-foot"><b>{len(collect_terms(kamus))}</b> censored terms  ·  '
                f'<b>{len(safe)}</b> safe words</div>')


# --------------------------------------------------------------------------- #
# Advanced Settings (technical, local engine only)
# --------------------------------------------------------------------------- #
def _field(label: str, value: str = "") -> None:
    """Field heading in the popover; ``value`` shows on the right in mono (sliders)."""
    right = f'<span class="mono">{value}</span>' if value else ""
    raw(st, f'<div class="adv-label"><span>{label}</span>{right}</div>')


def engine_settings(lang: str) -> dict:
    """Two equal columns, same label style everywhere, full-width controls."""
    with st.container(key="adv"):
        left, right = st.columns(2, gap="large")
    with left:
        with st.container(key="adv_l"):
            _field("Speech recognition engine (ASR)")
            # Only Faster-Whisper: Vosk has no official Indonesian model.
            # VoskEngine stays in core/ for later.
            st.selectbox("Engine", ["Faster-Whisper"], key="engine_name",
                         label_visibility="collapsed")
            lang_arg = None if lang == "auto" else lang
            _field("Model accuracy")
            acc = st.segmented_control("Accuracy", list(ACCURACY), default="Fast (tiny)",
                                       key="whisper_acc", label_visibility="collapsed",
                                       width="stretch") or "Fast (tiny)"
            size = ACCURACY[acc]
            engine: ASREngine = load_whisper(size).with_language(lang_arg)
            label = f"Whisper {size}"
            estatus = engine.status()
            color = P["green"] if estatus.ready else P["muted"]
            msg = (f"Whisper {size} is ready. It runs locally on the CPU (offline)."
                   if estatus.ready else
                   f"Whisper {size} could not be loaded. The first run needs "
                   f"internet to download the model.")
            raw(st, f'<div class="adv-status">{dot(color)}<span>{msg}</span></div>')
            _field("Simulation speed (files)")
            speed = st.segmented_control("Speed", list(SPEED), default="Fast Process",
                                         key="speed", label_visibility="collapsed",
                                         width="stretch") or "Fast Process"
    with right:
        with st.container(key="adv_r"):
            _field("Word matching")
            m_label = st.segmented_control("Method", list(MATCHER_LABELS), default="Fuzzy",
                                           key="matcher_v2", label_visibility="collapsed",
                                           width="stretch") or "Fuzzy"
            matcher = MATCHER_LABELS[m_label]
            raw(st, f'<div class="helper">{MATCHER_HELP[matcher]}</div>')
            threshold = 100.0
            if matcher != "Exact":
                key = f"thr_{matcher}"
                default = 85 if matcher == "Fuzzy" else 80
                _field("Similarity threshold", f"{st.session_state.get(key, default)}%")
                threshold = float(st.slider("Similarity threshold (%)", 70, 100, default, key=key,
                                            label_visibility="collapsed"))
            _field("Buffer delay", f"{st.session_state.get('delay', DEFAULT_DELAY):.1f}s")
            delay = float(st.slider("Buffer delay (seconds)", MIN_DELAY, MAX_DELAY,
                                    DEFAULT_DELAY, 0.1, key="delay", label_visibility="collapsed"))
            raw(st, '<div class="helper">Audio is held briefly so profanity can be masked '
                    'before it plays.</div>')
    return {"engine": engine, "engine_status": estatus, "engine_label": label,
            "matcher": matcher, "threshold": threshold, "delay": delay,
            "realtime": SPEED[speed]}


# --------------------------------------------------------------------------- #
# Pipeline helpers
# --------------------------------------------------------------------------- #
def build_pipeline(cfg: Settings, history: Optional[float] = None) -> CensorPipeline:
    matcher_cls = MATCHERS[f"{cfg.matcher} Match"]
    matcher = matcher_cls(cfg.terms, threshold=cfg.threshold, whitelist=cfg.whitelist)
    return CensorPipeline(cfg.engine, matcher, load_vad(), delay=cfg.delay, mode=cfg.mode,
                          padding=DEFAULT_PADDING, history_seconds=history)


def process_clip(cfg: Settings, slot) -> None:
    """Upload File / Record Audio: run the whole clip, with a progress bar."""
    mode = cfg.input_mode
    name = cfg.upload.name if mode == "file" else "test_recording.wav"
    try:
        src = FileSimulatorSource(cfg.upload.getvalue(), filename=cfg.upload.name,
                                  realtime=cfg.realtime, chunk_seconds=0.5)
    except RuntimeError as err:
        slot.info(str(err))
        return
    if src.duration < 0.3:
        slot.info("The recording is too short. Record at least 1 second.")
        return
    pipe = build_pipeline(cfg)
    st.session_state.results[mode] = {"pipe": pipe, "done": False, "name": name}
    bar = slot.progress(0.0, text="Starting audio analysis...")

    def _update(p: CensorPipeline, _out: np.ndarray) -> None:
        t = min(p.buffer.write_time, src.duration)
        bar.progress(min(1.0, t / src.duration),
                     text=f"Processing {t:.1f} / {src.duration:.1f} s  ·  "
                          f"{p.snapshot().words_censored} words censored")

    pipe.run(src, on_update=_update)
    st.session_state.results[mode]["done"] = True
    slot.empty()


def start_live(cfg: Settings) -> None:
    try:
        # history=None keeps the whole session for the head-to-head players.
        runner = LiveRunner(build_pipeline(cfg, history=None),
                            DeviceInputSource(device=cfg.mic))
        runner.start()
    except Exception as err:  # noqa: BLE001 - device busy, unsupported rate, ...
        st.session_state.live_error = f"Could not open the microphone: {err}"
        return
    st.session_state.results.pop("live", None)
    st.session_state.update(runner=runner, live_active=True, live_error=None)


def stop_live() -> None:
    runner: Optional[LiveRunner] = st.session_state.runner
    if runner:
        with st.spinner("Finishing the remaining audio..."):
            runner.stop()
        st.session_state.results["live"] = {"pipe": runner.pipeline, "done": True,
                                            "name": "live_session.wav",
                                            "original": runner.recording()}
        if runner.error:
            st.session_state.live_error = f"Live Mic stopped: {runner.error}"
    st.session_state.update(runner=None, live_active=False)


# --------------------------------------------------------------------------- #
# Monitor views
# --------------------------------------------------------------------------- #
def mon_top(where, badge_color: str, badge: str, metrics: list[str]) -> None:
    items = "".join(f"<span>{m}</span>" for m in metrics)
    raw(where, f'<div class="mon-badge">{dot(badge_color)}{badge}</div>'
               f'<div class="mon-metrics" style="margin-top:4px">{items}</div>')


def transcript_html(pipe: CensorPipeline, running: bool, full: bool = False) -> str:
    """Transcript paragraph; censored words get a soft red mark, hover shows the time.

    ``full`` is the result view: a normal paragraph instead of the live auto-scroll box.
    """
    words = pipe.transcript()
    box = "mon-canvas transcript full" if full else "mon-canvas transcript"
    if not words:
        text = ("Start speaking... the transcription appears here." if running
                else "No speech was captured.")
        return f'<div class="{box}"><div class="empty">{text}</div></div>'
    parts = []
    for w in words:
        cls = "w-hit" if w["censored"] else ("" if w["final"] else "w-partial")
        tip = f'{w["start"]:.2f}s - {w["end"]:.2f}s' + ("  ·  censored" if w["censored"] else "")
        parts.append(f'<span class="{cls}" title="{tip}">{html.escape(w["word"])}</span>')
    return f'<div class="{box}"><div>{" ".join(parts)}</div></div>'


def standby(cfg: Settings, blocker: str) -> None:
    titles = {
        "file": ("Choose an audio file to start",
                 "After processing, this monitor shows original vs. censored audio, "
                 "the waveform, and the list of censored words."),
        "record": ("Record one test sentence",
                   "Press the microphone button, say a sentence, stop, then press Process Audio."),
        "live": ("Press Start Live, then speak",
                 "The transcription appears as you speak. Profanity is marked in red."),
    }
    title, sub = titles[cfg.input_mode]
    with st.container(key="monitor_standby"):
        top = st.container()
        mon_top(top, P["muted"], "Standby", [html.escape(cfg.spec)])
        raw(st, f'<div class="mon-canvas standby"><div class="standby-title">{title}</div>'
                f'<div class="standby-sub">{html.escape(blocker) if blocker else sub}</div></div>')


def details(cfg: Settings, pipe: CensorPipeline, key: str) -> None:
    """The two closed expanders: sound graph, and history + technical details."""
    snap = pipe.snapshot()
    lat = snap.latency
    original, offset = pipe.original_audio()
    censored = pipe.censored_audio()
    with st.expander("View Waveform (Original vs. Censored)", expanded=False):
        fig = waveform_comparison(
            original, censored,
            [{"start": e.start, "end": e.end, "label": f'"{e.word}" ({e.start:.2f}s)'}
             for e in snap.log],
            padding=pipe.padding, time_offset=offset,
            height=320, titles=("Original", "Censored"), x_title="Time (seconds)",
            colors={"original": P["blue"], "censored": P["green"], "band": P["red"],
                    "text": P["ink"], "muted": P["muted"], "grid": P["line"],
                    "font": '"IBM Plex Sans", -apple-system, sans-serif'})
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False},
                        key=f"wave_{key}", theme=None)
    with st.expander("View Word Log & Technical Details", expanded=False):
        safe = lat["count"] > 0 and lat["rtf"] < 1.0
        sub = (f"Safe · faster than real time (RTF {lat['rtf']:.2f})" if safe else
               f"Slower than real time (RTF {lat['rtf']:.2f})" if lat["count"]
               else "No data")
        late = snap.late_seconds
        count = snap.words_censored
        words_sub = ("No words detected" if not count else
                     "All masked in time" if late <= 1e-6 else
                     f"{late:.1f} s slipped through")
        c1, c2, c3 = st.columns(3)
        raw(c1, card("Processing latency", f"{lat['mean_ms']:.0f}", "ms", sub))
        raw(c2, card("Words censored", f"{count}", "words", words_sub))
        raw(c3, card("Buffer delay", f"{snap.delay:.1f}", "s",
                     f"ASR every {pipe.hop:.1f} s · window {pipe.window:.1f} s"))
        rows = [e.as_row() for e in snap.log]
        if not rows:
            raw(st, '<div class="helper" style="margin-top:8px">No words were censored.</div>')
            return
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch", key=f"log_{key}",
                     column_config={
                         "Timestamp": st.column_config.NumberColumn(format="%.2f s", width="small"),
                         "Similarity (%)": st.column_config.ProgressColumn(
                             min_value=0, max_value=100, format="%.1f", width="small")})


def result_view(cfg: Settings, res: dict, key: str) -> None:
    """Result monitor: summary + head-to-head players (+ transcript for live)."""
    pipe: CensorPipeline = res["pipe"]
    snap = pipe.snapshot()
    lat = snap.latency
    count = snap.words_censored
    censored = pipe.censored_audio()
    # Live keeps its own full raw recording; files use the pipeline's copy.
    original = res.get("original")
    if original is None:
        original = pipe.original_audio()[0]
    n = min(original.size, censored.size)
    original, censored = original[:n], censored[:n]
    with st.container(key=f"monitor_{key}"):
        top, dl = st.columns([4, 1.3], vertical_alignment="center")
        badge = (f"{count} word{'s' if count != 1 else ''} censored" if count
                 else "No profanity found")
        metrics = []
        if lat["count"]:
            ok = lat["rtf"] < 1.0
            metrics.append(f"Latency <b>{lat['mean_ms']:.0f} ms</b> ({'safe' if ok else 'slow'})")
        metrics.append(f"Duration <b>{snap.stream_time:.1f}s</b>")
        if key == "live":
            metrics.append(f"{len(pipe.transcript())} words transcribed")
        if not res["done"]:
            metrics.append("stopped before the end")
        mon_top(top, P["orange"] if count else P["green"], badge, metrics)
        if censored.size:
            wav = to_wav_bytes(censored)
            name = (res["name"].rsplit(".", 1)[0] or "bipin") + "_censored.wav"
            dl.download_button("Download WAV", wav, file_name=name, mime="audio/wav",
                               icon=":material/download:", width="stretch", key=f"dl_{key}")
        if not censored.size:
            raw(st, '<div class="helper">No audio has finished processing yet.</div>')
            return
        left, right = st.columns(2, gap="medium")
        with left:
            raw(st, f'<div class="track-label">{dot(P["blue"])}Original Audio <span>Before</span></div>')
            st.audio(to_wav_bytes(original), format="audio/wav")
        with right:
            raw(st, f'<div class="track-label">{dot(P["green"])}Censored Audio '
                    f'<span>After</span></div>')
            st.audio(wav, format="audio/wav")
        # Same number as the censor log, the graph and the audio.
        raw(st, f'<div class="track-label" style="margin-top:4px">Transcription '
                f'<span>{count} censored word{"s" if count != 1 else ""} marked in red · '
                f'hover a word to see its time</span></div>')
        raw(st, transcript_html(pipe, running=False, full=True))
    details(cfg, pipe, key)


def live_monitor(cfg: Settings) -> None:
    """Refreshed twice per second while Live Mic runs."""
    runner: Optional[LiveRunner] = st.session_state.runner
    if st.session_state.live_active and not (runner and runner.running):
        stop_live()        # thread ended on its own (error or device lost)
        st.rerun()
    if runner is None:
        return
    pipe = runner.pipeline
    snap = pipe.snapshot()
    status = snap.status if snap.status != STANDBY else LISTENING
    t = runner.recorded_seconds
    metrics = [f"{int(t // 60):02d}:{t % 60:04.1f}",
               f"Latency <b>{snap.latency['last_ms']:.0f} ms</b>",
               f"<b>{snap.words_censored}</b> censored",
               f"Buffer <b>{snap.delay:.1f}s</b>"]
    if runner.backlog_seconds >= 1.0:
        metrics.append(f"ASR queue <b>{runner.backlog_seconds:.1f}s</b>")
    with st.container(key="monitor_live_run"):
        top, legend = st.columns([4, 2], vertical_alignment="center")
        mon_top(top, STATUS_COLOR[status], STATUS_TEXT[status], metrics)
        raw(legend, f'<div class="legend" style="justify-content:flex-end">'
                    f'<i>{dot(P["ink"])}Final</i><i>{dot(P["muted"])}Partial</i>'
                    f'<i>{dot(P["red"])}Censored</i></div>')
        raw(st, transcript_html(pipe, running=True))


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
brand, mode_col, words_col, pop_col = st.columns([2.1, 3.2, 1.25, 1.75],
                                                 vertical_alignment="center")
raw(brand, '<p class="brand-title">Bipin</p>'
           '<div class="brand-sub">Real-time profanity filter</div>')
with mode_col.container(key="mode"):
    input_mode = st.segmented_control("Input mode", list(MODES), format_func=MODES.get,
                                      default="file", key="input_mode",
                                      label_visibility="collapsed") or "file"
n_terms = len(collect_terms(st.session_state.kamus))
if words_col.button(f":material/menu_book: Word List · {n_terms}", width="stretch"):
    word_drawer()

# Leaving Live Mic stops the microphone.
if input_mode != "live" and st.session_state.live_active:
    stop_live()

with st.container(key="chassis"):
    with st.container(key="deck"):
        c_l1, c_lang, c_l2, c_eff, c_stat = st.columns([0.75, 2.5, 0.55, 1.9, 2.6],
                                                       vertical_alignment="center")
        raw(c_l1, '<div class="ctrl-label">Language</div>')
        lang_label = c_lang.segmented_control("Language", list(LANGS), default="Indonesian",
                                              key="lang", label_visibility="collapsed") \
            or "Indonesian"
        raw(c_l2, '<div class="ctrl-label">Effect</div>')
        sensor = c_eff.segmented_control("Effect", list(SENSOR), default="Beep 1000 Hz",
                                         key="sensor", label_visibility="collapsed") \
            or "Beep 1000 Hz"
        status_slot = c_stat.empty()
        input_slot = st.container()
    progress_slot = st.empty()
    monitor_slot = st.container()

    with input_slot:
        pane, stop_col, go_col = st.columns([5.2, 1, 1.7], vertical_alignment="top")
        upload, mic, mic_ready = None, None, True
        with pane:
            if input_mode == "file":
                upload = st.file_uploader("Audio file", type=FILE_TYPES, key="upload",
                                          label_visibility="collapsed")
                raw(st, '<div class="input-note">' + (
                    "WAV, MP3, or video (MP4, MOV, MKV)." if ffmpeg_available()
                    else "WAV only. Install ffmpeg to open MP3.") + '</div>')
            elif input_mode == "record":
                upload = st.audio_input("Record audio", sample_rate=16000, key="recorder",
                                        label_visibility="collapsed")
            else:
                status = DeviceInputSource.check()
                mic_ready = status.ready
                mics = DeviceInputSource.list_microphones() if status.ready else []
                names = {DEFAULT_MIC: "System default microphone",
                         **{d["index"]: d["name"] for d in mics}}
                choice = st.selectbox("Microphone", list(names), format_func=names.get, key="mic",
                                      disabled=st.session_state.live_active,
                                      label_visibility="collapsed")
                mic = None if choice == DEFAULT_MIC else choice
                raw(st, '<div class="input-note">' + (
                    "The transcription runs in real time while you speak."
                    if status.ready else "No microphone found. Connect one, "
                    "then reload the page.") + '</div>')

kamus = st.session_state.kamus
with pop_col.popover("Advanced Settings", icon=":material/tune:", width="stretch"):
    adv = engine_settings(LANGS[lang_label])

cfg = Settings(**adv, lang=LANGS[lang_label], mode=SENSOR[sensor],
               terms=collect_terms(kamus), whitelist=collect_whitelist(kamus),
               input_mode=input_mode, upload=upload, mic=mic)
ready_color = P["green"] if cfg.engine_status.ready else P["muted"]
raw(status_slot, f'<div class="deck-status mono">{dot(ready_color)}'
                 f'{html.escape(cfg.spec)}</div>')

live_running = bool(st.session_state.runner and st.session_state.runner.running)
blocker = ("The speech engine is not ready. Open Advanced Settings."
           if not cfg.engine_status.ready else
           "Turn on at least one category in Word List." if not cfg.terms else
           "No microphone available." if input_mode == "live" and not mic_ready else "")
if input_mode == "live":
    can_go = not blocker and not live_running
    go_label = "Start Live"
else:
    can_go = not blocker and upload is not None
    go_label = "Process Audio"

go = go_col.button(go_label, type="primary", width="stretch", disabled=not can_go, key="run_go")
stop = stop_col.button("Stop", width="stretch", key="run_stop",
                       disabled=input_mode == "live" and not live_running)

if input_mode == "live":
    if stop and live_running:
        stop_live()
        st.rerun()       # redraw buttons: Start Live on, Stop off
    if go:
        start_live(cfg)
        if st.session_state.live_active:
            st.rerun()   # redraw buttons: Stop on, Start Live off
    runner = st.session_state.runner
    if runner and runner.running:
        # Changes in the deck, drawer or settings apply without a restart.
        runner.pipeline.set_delay(cfg.delay)
        runner.pipeline.set_mode(cfg.mode)
        runner.pipeline.set_terms(cfg.terms)
        runner.pipeline.set_whitelist(cfg.whitelist)
    with monitor_slot:
        if st.session_state.live_error:
            st.info(st.session_state.live_error)
        if runner and runner.running:
            st.fragment(run_every=0.5)(live_monitor)(cfg)
        elif "live" in st.session_state.results:
            result_view(cfg, st.session_state.results["live"], "live")
        else:
            standby(cfg, blocker)
else:
    if go:
        process_clip(cfg, progress_slot)
    res = st.session_state.results.get(input_mode)
    with monitor_slot:
        if res:
            result_view(cfg, res, input_mode)
        else:
            standby(cfg, blocker)
