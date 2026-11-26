"""
Streamlit Web Interface for RAG Capstone — Kora.

Redesigned with a flat, minimal, card-based design system.
Light/dark theme follows OS @media preference automatically.
All data is real — no hardcoded placeholders.
"""
import os
import sys
from pathlib import Path
import json
import base64
import uuid
import datetime
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# Ensure repository root is on sys.path so `import src...` succeeds under Streamlit
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

API_BASE_URL    = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
SESSION_MAP_PATH = "eval/session_map.json"

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = _ASSETS_DIR / "kora.png"
_LOGO_IMG = Image.open(LOGO_PATH) if LOGO_PATH.exists() else "\u2697"
_LOGO_B64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8") if LOGO_PATH.exists() else ""
LOGO_DATA_URI = f"data:image/png;base64,{_LOGO_B64}" if _LOGO_B64 else ""

def _icon_uri(name: str) -> str:
    """Return a base64 data URI for a PNG in the assets directory."""
    p = _ASSETS_DIR / name
    return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" if p.exists() else ""

# Nav icon data URIs — pure-black silhouette PNGs, dark-mode handled by CSS filter
_NAV_ICON_CHAT    = _icon_uri("chat (1).png") or _icon_uri("chat.png")
_NAV_ICON_SOURCE  = _icon_uri("source.png")
_NAV_ICON_HISTORY = _icon_uri("chathistory.png")
_NAV_ICON_PROFILE = _icon_uri("user_profile.png")

# Chat avatar image paths (st.chat_message accepts absolute path strings)
_AVATAR_BOT  = str(_ASSETS_DIR / "kora.png")
_AVATAR_USER = str(_ASSETS_DIR / "user_avatar.png")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kora",
    page_icon=_LOGO_IMG,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Beaker / Flask SVGs ──────────────────────────────────────────────────────
BEAKER_SVG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--accent);vertical-align:middle;"><path d="M10 2v7.31L4.19 19.46A2 2 0 0 0 5.89 22h12.22a2 2 0 0 0 1.7-2.54L14 9.31V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/></svg>'
BEAKER_SVG_LG = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--accent);vertical-align:middle;"><path d="M10 2v7.31L4.19 19.46A2 2 0 0 0 5.89 22h12.22a2 2 0 0 0 1.7-2.54L14 9.31V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/></svg>'
BEAKER_SVG_SM = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="color:var(--accent);vertical-align:middle;margin-right:4px;"><path d="M10 2v7.31L4.19 19.46A2 2 0 0 0 5.89 22h12.22a2 2 0 0 0 1.7-2.54L14 9.31V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/></svg>'


# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM — flat, card-based, OS light/dark
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ─────────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
    font-size: 15px;
}

/* ── CSS variables: light ───────────────────────────────────────────────── */
:root {
    --bg:           #f8f9fa;
    --surface:      #ffffff;
    --surface2:     #f1f3f5;
    --border:       #e2e5ea;
    --border2:      #ced4da;
    --text:         #1a1d23;
    --text2:        #4a5568;
    --text3:        #8492a6;
    --accent:       #2563eb;
    --accent-faint: #eff6ff;
    --accent-dim:   rgba(37, 99, 235, 0.12);
    --success:      #16a34a;
    --success-bg:   #f0fdf4;
    --success-border: #bbf7d0;
    --amber:        #d97706;
    --amber-bg:     #fffbeb;
    --amber-border: #fde68a;
    --error:        #dc2626;
    --error-bg:     #fef2f2;
    --sidebar-bg:   #f1f3f5;
    --nav-active:   #eff6ff;
    --nav-active-border: #bfdbfe;
    --shadow:       0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.04);
    --radius-sm:    6px;
    --radius-md:    12px;
    --radius-pill:  9999px;
}

/* ── CSS variables: dark ────────────────────────────────────────────────── */
@media (prefers-color-scheme: dark) {
    :root {
        --bg:           #0f1117;
        --surface:      #1a1d27;
        --surface2:     #23263a;
        --border:       #2d3148;
        --border2:      #3d4166;
        --text:         #e8eaf2;
        --text2:        #94a3b8;
        --text3:        #64748b;
        --accent:       #3b82f6;
        --accent-faint: rgba(59, 130, 246, 0.08);
        --accent-dim:   rgba(59, 130, 246, 0.15);
        --success:      #22c55e;
        --success-bg:   rgba(34, 197, 94, 0.1);
        --success-border: rgba(34, 197, 94, 0.25);
        --amber:        #f59e0b;
        --amber-bg:     rgba(245, 158, 11, 0.1);
        --amber-border: rgba(245, 158, 11, 0.25);
        --error:        #f87171;
        --error-bg:     rgba(248, 113, 113, 0.1);
        --sidebar-bg:   #13151f;
        --nav-active:   rgba(59, 130, 246, 0.12);
        --nav-active-border: rgba(59, 130, 246, 0.3);
        --shadow:       0 1px 3px rgba(0,0,0,.3);
    }
}

/* ── Streamlit overrides ─────────────────────────────────────────────────── */
.stApp { background-color: var(--bg); color: var(--text); }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
    display: block !important;
    visibility: visible !important;
}
section[data-testid="stSidebar"] > div { padding: 1rem 0.75rem; }

/* Keep Streamlit header transparent and accessible for sidebar collapse/expand controls */
header[data-testid="stHeader"] {
    background: transparent !important;
    display: flex !important;
    visibility: visible !important;
    height: 3rem !important;
    z-index: 100 !important;
}

/* Ensure sidebar collapse/expand button is always visible and styled */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    z-index: 1000 !important;
    color: var(--text) !important;
    background-color: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.25rem !important;
}

div[data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 1.5rem !important; }

/* Input fields */
.stTextInput input, .stTextArea textarea {
    background-color: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
    padding: 0.5rem 0.75rem !important;
    font-size: 0.9rem !important;
    transition: border-color .15s;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim) !important;
    outline: none !important;
}

/* BaseWeb input & textarea overrides — prevents default Streamlit red/coral focus border */
[data-baseweb="textarea"],
[data-baseweb="base-input"],
div[data-testid="stTextArea"] > div {
    background-color: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-sm) !important;
    transition: border-color .15s, box-shadow .15s !important;
}
[data-baseweb="textarea"]:focus-within,
[data-baseweb="base-input"]:focus-within,
div[data-testid="stTextArea"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim) !important;
}

/* Remove browser's native password reveal/clear eye icon that pops up on focus/typing (Edge / Windows Chromium) */
input::-ms-reveal,
input::-ms-clear,
input[type="password"]::-ms-reveal,
input[type="password"]::-ms-clear {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
input::-webkit-credentials-auto-fill-button {
    visibility: hidden !important;
    display: none !important;
    pointer-events: none !important;
}

/* Fix: password eye-toggle button — strip blue/accent background so it blends with the input */
[data-testid="InputToggleShowPassword"],
[data-baseweb="base-input"] button {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    color: var(--text3) !important;
    padding: 0 0.4rem !important;
    cursor: pointer !important;
    border-radius: 0 !important;
    transition: color .15s !important;
}
[data-testid="InputToggleShowPassword"]:hover,
[data-baseweb="base-input"] button:hover {
    color: var(--text) !important;
    background: transparent !important;
    background-color: transparent !important;
}

.stTextInput label, .stTextArea label {
    color: var(--text2) !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    margin-bottom: 0.3rem !important;
}

/* Chat input */
.stChatInput textarea {
    background-color: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-pill) !important;
    color: var(--text) !important;
    padding-left: 1.25rem !important;
}
.stChatInput textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim) !important;
}

/* Fix: submit (arrow) button misaligned on initial empty-state render.
   Streamlit's chat-input wrapper defaults to align-items:flex-end, which
   pins the button to the bottom of the textarea before the layout has
   stabilised (first load shows the button out of position; it only snaps
   to the correct spot after the first message triggers a re-render).
   Forcing align-items:center on the container and align-self:center on the
   button ensures correct vertical positioning from the very first paint. */
[data-testid="stChatInputContainer"] {
    align-items: center !important;
}
[data-testid="stChatInputContainer"] > div {
    align-items: center !important;
}
[data-testid="stChatInputContainer"] button[data-testid="stChatInputSubmitButton"],
.stChatInput button {
    align-self: center !important;
    margin-bottom: 0 !important;
    position: relative !important;
    bottom: auto !important;
    top: auto !important;
}

/* Hide floating "Press Enter to submit" tooltip */
[data-testid="InputInstructions"] {
    display: none !important;
}

/* Primary buttons → pill style */
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"], .stFormSubmitButton > button {
    background-color: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-pill) !important;
    padding: 0.55rem 1.4rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.01em !important;
    transition: opacity .15s, transform .1s !important;
    cursor: pointer !important;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover, .stFormSubmitButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}

/* Secondary / default buttons → pill outline */
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"], .stButton > button:not([kind]):not([data-testid="stBaseButton-primary"]) {
    background-color: transparent !important;
    color: var(--text2) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-pill) !important;
    padding: 0.45rem 1.1rem !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    transition: border-color .15s, background .15s !important;
}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover, .stButton > button:not([kind]):not([data-testid="stBaseButton-primary"]):hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    background-color: var(--accent-faint) !important;
}

/* ── Sidebar navigation — 2×2 icon-only grid ──────────────────────────────── */

/* Grid container holding the two st.columns wrapping the nav buttons */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] {
    margin-bottom: 0 !important;
}

/* Center button within the Streamlit column wrapper */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] div[data-testid="stButton"],
section[data-testid="stSidebar"] div[class*="st-key-nav_"] .stButton {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    width: 100% !important;
}

/* Base icon button: small rounded-rectangle, centred */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button {
    width: 56px !important;
    min-width: 56px !important;
    height: 42px !important;
    min-height: 42px !important;
    border-radius: 8px !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    position: relative !important;
    overflow: hidden !important;
    transition: all 0.18s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-sizing: border-box !important;
    margin: 0 auto !important;
}

/* Hide any text rendered inside the button (label is a space) */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button span,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button div[data-testid="stMarkdownContainer"] {
    font-size: 0 !important;
    line-height: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    display: none !important;
}

/* Icon image injected via background-image per button key — perfectly centered */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before {
    content: "" !important;
    display: block !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
    width: 22px !important;
    height: 22px !important;
    min-width: 22px !important;
    min-height: 22px !important;
    background-size: contain !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    flex-shrink: 0 !important;
    pointer-events: none !important;
    z-index: 2 !important;
}

/* Per-button icon images (light mode: black icons) */
div[class*="st-key-nav_chat"] button::before    { background-image: var(--nav-icon-chat) !important; }
div[class*="st-key-nav_ingest"] button::before  { background-image: var(--nav-icon-source) !important; }
div[class*="st-key-nav_hist"] button::before    { background-image: var(--nav-icon-history) !important; }
div[class*="st-key-nav_prof"] button::before    { background-image: var(--nav-icon-profile) !important; }

/* Inactive: subtle surface with border */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="secondary"],
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:not([data-testid="stBaseButton-primary"]):not([kind="primary"]) {
    background: color-mix(in srgb, var(--surface) 82%, transparent) !important;
    border: 1.5px solid color-mix(in srgb, var(--border) 92%, transparent) !important;
    box-shadow: 0 1px 3px rgba(0,0,0,.07) !important;
}
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-secondary"]:hover,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:not([data-testid="stBaseButton-primary"]):not([kind="primary"]):hover {
    background: color-mix(in srgb, var(--surface2) 92%, var(--accent-faint)) !important;
    border-color: color-mix(in srgb, var(--accent) 46%, var(--border2)) !important;
    transform: scale(1.07) !important;
    box-shadow: 0 4px 14px rgba(0,0,0,.14) !important;
}

/* Active: accent tint + accent border (not solid fill) */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"] {
    background: var(--nav-active) !important;
    border: 2px solid var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim), 0 3px 10px var(--accent-dim) !important;
}
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]:hover,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"]:hover {
    filter: brightness(1.05) !important;
    transform: scale(1.05) !important;
}
/* Keep icon visible on active in light mode (accent bg is light, icon stays dark) */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]::before,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"]::before {
    filter: none !important;
}

/* Dark mode: invert black silhouettes to white so they're visible on dark sidebar */
@media (prefers-color-scheme: dark) {
    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before {
        filter: invert(1) !important;
    }
    /* Active dark: accent tint is semi-transparent so icon must remain inverted */
    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]::before,
    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"]::before {
        filter: invert(1) !important;
    }
}
[data-theme="dark"] section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before,
[data-theme="dark"] section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]::before,
[data-theme="dark"] section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"]::before,
[data-base="dark"] section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before,
[data-base="dark"] section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]::before {
    filter: invert(1) !important;
}

/* Chat message custom avatars */
div[data-testid="stChatMessage"] div[data-testid*="stChatMessageAvatar"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 50% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 1px 2px rgba(0,0,0,.06) !important;
    padding: 2px !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}
div[data-testid="stChatMessage"] div[data-testid*="stChatMessageAvatar"] img {
    object-fit: contain !important;
    width: 100% !important;
    height: 100% !important;
}
/* Invert only user silhouette in dark mode, preserve full-color Kora bot avatar */
@media (prefers-color-scheme: dark) {
    div[data-testid="stChatMessage"] div[data-testid*="stChatMessageAvatarUser"] img {
        filter: invert(1) !important;
    }
}
[data-theme="dark"] div[data-testid="stChatMessage"] div[data-testid*="stChatMessageAvatarUser"] img,
[data-base="dark"] div[data-testid="stChatMessage"] div[data-testid*="stChatMessageAvatarUser"] img {
    filter: invert(1) !important;
}

/* Selectbox */
.stSelectbox select, [data-baseweb="select"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
    font-size: 0.88rem !important;
}

/* Slider */
.stSlider [data-testid="stSliderThumb"] { background: var(--accent) !important; }
.stSlider [data-testid="stSliderTrack"] > div:first-child { background: var(--accent) !important; }

/* Divider */
hr { border-color: var(--border) !important; margin: 0.75rem 0 !important; }

/* Captions */
.stCaption, .stChatMessage .stCaption {
    color: var(--text3) !important;
    font-size: 0.78rem !important;
}

/* Expander */
details summary {
    color: var(--text2) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}
details[open] { border: 1px solid var(--border) !important; border-radius: var(--radius-sm) !important; }

/* Alert / info boxes */
.stAlert { border-radius: var(--radius-sm) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

/* ── Component classes ───────────────────────────────────────────────────── */

/* Card */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.25rem;
    box-shadow: var(--shadow);
}
.card-sm {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.7rem 0.9rem;
}

/* Pill badge */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.22rem 0.65rem;
    border-radius: var(--radius-pill);
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1;
    white-space: nowrap;
}
.badge-accent {
    background: var(--accent-dim);
    color: var(--accent);
    border: 1px solid rgba(59,130,246,.25);
}
.badge-success {
    background: var(--success-bg);
    color: var(--success);
    border: 1px solid var(--success-border);
}
.badge-amber {
    background: var(--amber-bg);
    color: var(--amber);
    border: 1px solid var(--amber-border);
}
.badge-muted {
    background: var(--surface2);
    color: var(--text3);
    border: 1px solid var(--border);
}

/* Metric card (sidebar stats) */
.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.6rem 0.75rem;
}
.metric-val {
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
}
.metric-lbl {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text3);
    margin-top: 0.15rem;
    letter-spacing: 0.02em;
}

/* Pill button (HTML, not Streamlit widget) */
.pill-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 1rem;
    background: transparent;
    border: 1px solid var(--border2);
    border-radius: var(--radius-pill);
    color: var(--text2);
    font-size: 0.83rem;
    font-weight: 500;
    cursor: pointer;
    transition: border-color .15s, color .15s;
    text-decoration: none;
}
.pill-btn:hover { border-color: var(--accent); color: var(--accent); }

/* Nav item (sidebar) */
.nav-item {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.55rem 0.75rem;
    border-radius: var(--radius-sm);
    color: var(--text2);
    font-size: 0.88rem;
    font-weight: 500;
    cursor: pointer;
    transition: background .12s, color .12s;
    margin: 0.1rem 0;
    border: 1px solid transparent;
}
.nav-item:hover { background: var(--surface); color: var(--text); }
.nav-item.active {
    background: var(--nav-active);
    color: var(--accent);
    border-color: var(--nav-active-border);
    font-weight: 600;
}

/* Wordmark */
.wordmark {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.02em;
    padding: 0.5rem 0.2rem 0.75rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.5rem;
}
.wordmark .dot { color: var(--accent); }

/* Section label */
.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text3);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin: 0.9rem 0 0.4rem;
    padding: 0 0.1rem;
}

/* Source card (under assistant message) */
.source-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.55rem 0.8rem;
    font-size: 0.82rem;
    line-height: 1.4;
}
.source-card-title { font-weight: 600; color: var(--text); margin-bottom: 0.15rem; }
.source-card-meta  { color: var(--text3); font-size: 0.75rem; }
.source-card-link  { font-size: 0.75rem; color: var(--accent); text-decoration: none; opacity: 0.85; }
.source-card-link:hover { opacity: 1; text-decoration: underline; }

/* Refusal notice */
.refusal-notice {
    background: var(--accent-faint);
    border: 1px solid rgba(59,130,246,.2);
    border-left: 3px solid var(--accent);
    border-radius: var(--radius-sm);
    padding: 0.75rem 1rem;
    color: var(--text2);
    font-size: 0.88rem;
    line-height: 1.55;
}
.refusal-notice strong { display: block; color: var(--accent); font-size: 0.75rem; letter-spacing: .04em; text-transform: uppercase; margin-bottom: 0.3rem; }

/* Stage progress (three-dot) */
.stage-progress {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.55rem 0.85rem;
    background: var(--accent-faint);
    border: 1px solid var(--accent-dim);
    border-radius: var(--radius-sm);
}
.stage-label { font-size: 0.86rem; color: var(--text2); font-weight: 500; }
.stage-dots span {
    display: inline-block;
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent);
    animation: dot-bounce 1.2s infinite ease-in-out;
}
.stage-dots span:nth-child(2) { animation-delay: .2s; }
.stage-dots span:nth-child(3) { animation-delay: .4s; }
@keyframes dot-bounce {
    0%,80%,100% { transform: scale(.55); opacity: .35; }
    40%          { transform: scale(1);   opacity: 1;   }
}

/* Login page */
.login-wrap {
    max-width: 400px;
    margin: 3.5rem auto 0;
}
div[data-testid="stForm"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 2.25rem 2.25rem 1.85rem !important;
    box-shadow: var(--shadow) !important;
}
.login-heading { font-size: 1.75rem; font-weight: 700; color: var(--text); margin: 0.85rem 0 0.2rem; }
.login-sub     { font-size: 0.88rem; color: var(--text3); margin-bottom: 1.5rem; }
.jwt-note {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    color: var(--text3);
    margin: 0.6rem 0 1.1rem;
}

/* Ingest drop zone */
.drop-zone {
    border: 2px dashed var(--border2);
    border-radius: var(--radius-md);
    padding: 2.5rem 1.5rem;
    text-align: center;
    background: var(--surface);
    transition: border-color .2s;
}
.drop-zone:hover { border-color: var(--accent); }
.drop-zone-icon { font-size: 2rem; color: var(--text3); margin-bottom: 0.6rem; }
.drop-zone-title { font-size: 1rem; font-weight: 600; color: var(--text); margin-bottom: 0.25rem; }
.drop-zone-sub   { font-size: 0.82rem; color: var(--text3); }

/* Source row (ingest page) */
.source-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.8rem 0.9rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    margin-bottom: 0.5rem;
}
.source-row-icon { color: var(--accent); font-size: 1.1rem; flex-shrink: 0; }
.source-row-info { flex: 1; min-width: 0; }
.source-row-name { font-weight: 600; font-size: 0.88rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.source-row-meta { font-size: 0.76rem; color: var(--text3); margin-top: 0.1rem; }

/* Eval table */
.eval-tbl { width: 100%; border-collapse: collapse; font-size: 0.79rem; margin: 0.3rem 0; }
.eval-tbl th { color: var(--text3); text-align: left; padding: 0.25rem 0.35rem; border-bottom: 1px solid var(--border); font-weight: 600; font-size: 0.72rem; letter-spacing: .04em; text-transform: uppercase; }
.eval-tbl td { padding: 0.3rem 0.35rem; color: var(--text2); border-bottom: 1px solid var(--border); }
.eval-tbl td.num { font-variant-numeric: tabular-nums; text-align: right; color: var(--text); font-weight: 600; }

/* Error inline */
.inline-error {
    font-size: 0.82rem;
    color: var(--error);
    margin-top: 0.4rem;
    display: flex;
    align-items: center;
    gap: 0.3rem;
}
</style>
""", unsafe_allow_html=True)

# ── Inject nav icon data-URIs as CSS custom properties & direct button rules ──
# The static CSS references var(--nav-icon-*); we define both the variables
# and direct per-key rules so browser icon rendering is guaranteed.
st.markdown(f"""
<style>
:root {{
    --nav-icon-chat:    url("{_NAV_ICON_CHAT}");
    --nav-icon-source:  url("{_NAV_ICON_SOURCE}");
    --nav-icon-history: url("{_NAV_ICON_HISTORY}");
    --nav-icon-profile: url("{_NAV_ICON_PROFILE}");
}}
div[class*="st-key-nav_chat"] button::before,
div.st-key-nav_chat button::before {{ background-image: url("{_NAV_ICON_CHAT}") !important; }}

div[class*="st-key-nav_ingest"] button::before,
div.st-key-nav_ingest button::before {{ background-image: url("{_NAV_ICON_SOURCE}") !important; }}

div[class*="st-key-nav_hist"] button::before,
div.st-key-nav_hist button::before {{ background-image: url("{_NAV_ICON_HISTORY}") !important; }}

div[class*="st-key-nav_prof"] button::before,
div.st-key-nav_prof button::before {{ background-image: url("{_NAV_ICON_PROFILE}") !important; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA & ERROR HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _parse_error_detail(resp: requests.Response, default: str = "Error occurred") -> str:
    """Safely extract error message from response body, handling strings, lists, or plain text."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            detail = data.get("detail")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
            elif isinstance(detail, list):
                # FastAPI Pydantic validation error format: [{"loc": ..., "msg": ..., "type": ...}]
                msgs = [d.get("msg", str(d)) for d in detail if isinstance(d, dict)]
                if msgs:
                    return "; ".join(msgs)
                return str(detail)
            elif detail is not None:
                return str(detail)
            elif "error" in data:
                err = data["error"]
                if isinstance(err, str):
                    return err
                return str(err)
    except Exception:
        pass
    if resp.text and len(resp.text.strip()) < 300:
        return resp.text.strip()
    return default


def _fmt_breadcrumb(title: str, heading: str, title_max: int = 30, heading_max: int = 20) -> str:
    """
    Return a formatted citation breadcrumb string.

    Suppresses the heading when it duplicates the title — this happens for
    single-heading corpora (e.g. SciFact) where the chunk heading is the
    document title itself, producing a redundant "Title › Title" display.

    Duplication is detected generically: if either string is a prefix of
    the other (case-insensitive), the heading is omitted.
    """
    t = title.strip()
    h = heading.strip() if heading else ""
    if h:
        tl, hl = t.lower(), h.lower()
        # Suppress when one is a leading prefix of the other (handles truncation
        # in either direction: DB stores full title, UI clips heading, or vice-versa)
        if tl.startswith(hl) or hl.startswith(tl):
            h = ""
    t_display = t[:title_max] + "…" if len(t) > title_max else t
    return t_display + (" › " + h[:heading_max] if h else "")


@st.cache_data(ttl=60)
def load_grounding_sessions() -> dict:
    if os.path.exists(SESSION_MAP_PATH):
        try:
            with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@st.cache_data(ttl=30)
def load_base_corpora() -> dict:
    """
    Query database for base/ingested corpora (WHERE session_id IS NULL).
    Returns dict: {category: {"category": str, "doc_count": int, "chunk_count": int, "label": str}}
    """
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT COALESCE(c.category, 'base') AS cat,
                           COUNT(c.id) AS chunk_count,
                           COUNT(DISTINCT c.document_id) AS doc_count
                    FROM chunks c
                    WHERE c.session_id IS NULL
                    GROUP BY cat
                    ORDER BY chunk_count DESC;
                """)
                rows = cur.fetchall()
                out = {}
                for cat, chunk_count, doc_count in rows:
                    if chunk_count == 0:
                        continue
                    cat_name = "SciFact" if cat.lower() == "scifact" else cat.capitalize()
                    out[cat] = {
                        "category": cat,
                        "chunk_count": chunk_count,
                        "doc_count": doc_count,
                        "label": f"Corpus: {cat_name} ({doc_count:,} docs · {chunk_count:,} chunks)",
                    }
                return out
        finally:
            conn.close()
    except Exception as exc:
        print(f"[UI] Error loading base corpora: {exc}", flush=True)
        return {}


@st.cache_data(ttl=30)
def get_grounding_chunk_counts() -> dict[str, int]:
    """Check how many chunks actually exist in DB for each grounding session."""
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT session_id::text, COUNT(*)
                    FROM chunks
                    WHERE session_id IS NOT NULL
                    GROUP BY session_id;
                """)
                return {str(r[0]): r[1] for r in cur.fetchall()}
        finally:
            conn.close()
    except Exception:
        return {}


# Sentinel — distinguishes a genuinely missing / unparseable metric from a
# real zero value.  Any metric card whose value is _MISSING renders as an
# explicit "unavailable" state rather than showing 0.00 / 0%.
_MISSING = object()

_RETRIEVAL_PATH = "eval/results/retrieval_metrics.json"
_SESSION_PATH   = "eval/results/retest_20260906/session_metrics_rerank_on.json"


def _fmt_mtime(path: str) -> str:
    """Return file mtime as 'DD Mon YYYY', e.g. '26 Aug 2026'."""
    ts = os.path.getmtime(path)
    return datetime.datetime.fromtimestamp(ts).strftime("%d %b %Y")


@st.cache_data(ttl=300)
def load_eval_results() -> dict:
    """
    Read pre-computed benchmark results from eval/results/*.json.

    Returns a dict with keys:
      p5_retrieval  – retrieval benchmark metrics (or None if file missing/broken)
      p6_session    – session faithfulness metrics (or None if file missing/broken)
      as_of         – 'DD Mon YYYY' string from the older of the two file mtimes
                      (conservative staleness date); None if no files found
      errors        – list of human-readable error strings logged during loading
    """
    results: dict = {"p5_retrieval": None, "p6_session": None, "as_of": None, "errors": []}
    mtimes: list[str] = []

    # ── P5 Base Retrieval Metrics ─────────────────────────────────────────────
    if not os.path.exists(_RETRIEVAL_PATH):
        msg = f"[eval] retrieval metrics file not found: {_RETRIEVAL_PATH}"
        print(msg)
        results["errors"].append(msg)
    else:
        try:
            mtimes.append(_fmt_mtime(_RETRIEVAL_PATH))
            with open(_RETRIEVAL_PATH, "r", encoding="utf-8") as f:
                r = json.load(f)

            def _get_metric(section_key: str, field_key: str) -> float:
                """Raise KeyError with a clear message if the key is absent."""
                section = r.get(section_key)
                if section is None:
                    raise KeyError(f"Missing section '{section_key}' in {_RETRIEVAL_PATH}")
                if field_key not in section:
                    raise KeyError(f"Missing field '{field_key}' in section '{section_key}' of {_RETRIEVAL_PATH}")
                return float(section[field_key])

            results["p5_retrieval"] = {
                "pre": {
                    "recall": _get_metric("pre_rerank", "mean_recall_at_k"),
                    "mrr":    _get_metric("pre_rerank", "mrr"),
                    "ndcg":   _get_metric("pre_rerank", "mean_ndcg_at_k"),
                },
                "post": {
                    "recall": _get_metric("post_rerank", "mean_recall_at_k"),
                    "mrr":    _get_metric("post_rerank", "mrr"),
                    "ndcg":   _get_metric("post_rerank", "mean_ndcg_at_k"),
                },
            }
        except Exception as exc:
            msg = f"[eval] failed to load retrieval metrics: {exc}"
            print(msg)
            results["errors"].append(msg)
            results["p5_retrieval"] = None

    # ── P6 Session Faithfulness Metrics ──────────────────────────────────────
    if not os.path.exists(_SESSION_PATH):
        msg = f"[eval] session metrics file not found: {_SESSION_PATH}"
        print(msg)
        results["errors"].append(msg)
    else:
        try:
            mtimes.append(_fmt_mtime(_SESSION_PATH))
            with open(_SESSION_PATH, "r", encoding="utf-8") as f:
                s = json.load(f)

            rows     = s.get("rows", [])
            pos_rows = [r for r in rows if not r.get("negative")]
            pos_ans  = [r for r in pos_rows if (r.get("faithfulness") or 0.0) > 0.0]

            if "mean_faithfulness" not in s:
                raise KeyError(f"Missing key 'mean_faithfulness' in {_SESSION_PATH}")
            if "refusal_rate" not in s:
                raise KeyError(f"Missing key 'refusal_rate' in {_SESSION_PATH}")

            results["p6_session"] = {
                "n_total":               s.get("n_total", len(rows)),
                "n_positive":            s.get("n_positive", len(pos_rows)),
                "n_negative":            s.get("n_negative", 0),
                "refusal_rate":          float(s["refusal_rate"]),
                "pos_answered":          len(pos_ans),
                "answered_faithfulness": (
                    sum(r["faithfulness"] for r in pos_ans) / len(pos_ans)
                    if pos_ans else _MISSING
                ),
                "blended_faithfulness":  float(s["mean_faithfulness"]),
            }
        except Exception as exc:
            msg = f"[eval] failed to load session metrics: {exc}"
            print(msg)
            results["errors"].append(msg)
            results["p6_session"] = None

    # ── Staleness date: reflect the session faithfulness results file ────────
    if os.path.exists(_SESSION_PATH):
        ts = os.path.getmtime(_SESSION_PATH)
        results["as_of"] = datetime.datetime.fromtimestamp(ts).strftime("%d %b %Y")
    elif os.path.exists(_RETRIEVAL_PATH):
        ts = os.path.getmtime(_RETRIEVAL_PATH)
        results["as_of"] = datetime.datetime.fromtimestamp(ts).strftime("%d %b %Y")

    return results


@st.cache_data(ttl=10)
def load_custom_sessions(
    grounding_ids: tuple[str, ...],
    token: str | None,
    username: str | None,
    ingest_session_id: str | None,
    ingest_sources: tuple[tuple[tuple[str, object], ...], ...],
    ingest_corpus_label: str,
) -> dict:
    out = {}
    # 1. First attempt: fetch through API if authenticated
    if token:
        try:
            resp = requests.get(
                f"{API_BASE_URL}/sessions",
                headers={"Authorization": f"Bearer {token}"},
                timeout=4,
            )
            if resp.status_code == 200:
                data = resp.json().get("sessions", [])
                for s in data:
                    sid = str(s.get("session_id") or "")
                    if not sid or sid in grounding_ids:
                        continue
                    display = s.get("title") or s.get("filepath") or f"Session {sid[:8]}"
                    count = s.get("chunk_count", 0)
                    out[sid] = {
                        "session_id":   sid,
                        "title":        display,
                        "chunk_count":  count,
                        "source_urls":  s.get("source_urls", []),
                        "label":        f"{display[:30]}{'…' if len(display)>30 else ''} ({count} chunks)",
                    }
                if out:
                    return out
        except Exception as api_exc:
            print(f"[UI] API /sessions fetch failed, falling back to DB: {api_exc}", flush=True)

    # 2. Fallback: direct PostgreSQL connection (user-scoped)
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        with conn.cursor() as cur:
            user_id = -1
            if username:
                cur.execute("SELECT id FROM users WHERE username = %s;", (username,))
                urow = cur.fetchone()
                if urow:
                    user_id = urow[0]

            cur.execute("""
                SELECT session_id, COUNT(*) AS chunk_count,
                       MIN(doc_title) AS sample_title, MIN(filepath) AS sample_filepath,
                       array_agg(DISTINCT source_url) FILTER (WHERE source_url IS NOT NULL) AS source_urls,
                       array_agg(DISTINCT doc_title) FILTER (WHERE doc_title IS NOT NULL) AS doc_titles
                FROM chunks
                WHERE session_id IS NOT NULL
                  AND user_id = %s
                GROUP BY session_id
                ORDER BY MIN(id) ASC;
            """, (user_id,))
            rows = cur.fetchall()
        conn.close()
        for sid_raw, count, title, fpath, surls, doc_titles in rows:
            sid = str(sid_raw)
            if sid in grounding_ids:
                continue
            if doc_titles and len(doc_titles) > 1:
                display = ", ".join(doc_titles[:3])
            else:
                display = title or fpath or f"Session {sid[:8]}"
            out[sid] = {
                "session_id":   sid,
                "title":        display,
                "chunk_count":  count,
                "source_urls":  surls or [],
                "label":        f"{display[:30]}{'…' if len(display)>30 else ''} ({count} chunks)",
            }
    except Exception as exc:
        print(f"[UI] Error loading custom sessions from DB: {exc}", flush=True)

    # 3. In-memory overlay for current ingest session to ensure immediate dropdown visibility
    cur_ingest_sid = ingest_session_id
    indexed_sources = [d for d in map(dict, ingest_sources) if d.get("status") == "indexed"]
    if cur_ingest_sid and indexed_sources and cur_ingest_sid not in out:
        # Prefer user-defined corpus label; fall back to first document title
        user_label = (ingest_corpus_label or "").strip()
        first_title = user_label or indexed_sources[0].get("title") or indexed_sources[0].get("url") or f"Session {cur_ingest_sid[:8]}"
        total_chunks = sum(s.get("n_chunks", 0) for s in indexed_sources)
        out[cur_ingest_sid] = {
            "session_id":   cur_ingest_sid,
            "title":        first_title,
            "chunk_count":  total_chunks,
            "source_urls":  [s.get("url") for s in indexed_sources if s.get("url")],
            "label":        f"{first_title[:30]}{'…' if len(first_title)>30 else ''} ({total_chunks} chunks)",
        }

    return out


def load_corpus_summary() -> dict | None:
    try:
        from src.retrieve.hybrid_retriever import get_connection
        conn = get_connection()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FILTER (WHERE session_id IS NULL),
                       COUNT(*) FILTER (WHERE session_id IS NOT NULL),
                       COUNT(DISTINCT session_id) FILTER (WHERE session_id IS NOT NULL)
                FROM chunks;
            """)
            row = cur.fetchone()
        conn.close()
        return {
            "base_chunks":     row[0] or 0,
            "session_chunks":  row[1] or 0,
            "total_chunks":    (row[0] or 0) + (row[1] or 0),
            "active_sessions": row[2] or 0,
        }
    except Exception:
        return None


def invalidate_corpus_caches():
    """Remove cached corpus discovery after create/delete operations."""
    load_base_corpora.clear()
    get_grounding_chunk_counts.clear()
    load_custom_sessions.clear()


def render_copy_button(text: str, key: str):
    escaped_json = json.dumps(text)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        width: 100%;
        height: 100%;
        background: transparent !important;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
      }}
      .copy-btn {{
        width: 38px;
        height: 38px;
        min-width: 38px;
        min-height: 38px;
        box-sizing: border-box;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        color: #f1f5f9;
        cursor: pointer;
        padding: 0;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        transition: all 0.15s ease-in-out;
        outline: none;
      }}
      .copy-btn:hover {{
        color: #ffffff;
        border-color: rgba(255, 255, 255, 0.45);
        background: rgba(255, 255, 255, 0.10);
      }}
      .copy-btn:active {{
        transform: scale(0.96);
      }}
      .copy-btn.copied {{
        color: #22c55e !important;
        border-color: rgba(34, 197, 94, 0.6) !important;
        background: rgba(34, 197, 94, 0.14) !important;
      }}
    </style>
    </head>
    <body>
      <button class="copy-btn" id="{key}" title="Copy answer">
        <svg id="icon-copy" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="9" y="9" width="13" height="13" rx="2.5" ry="2.5"></rect>
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
        </svg>
        <svg id="icon-check" style="display:none;" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="20 6 9 17 4 12"></polyline>
        </svg>
      </button>
      <script id="copy-data" type="application/json">{escaped_json}</script>
      <script>
        (function() {{
          const btn = document.getElementById('{key}');
          const iconCopy = document.getElementById('icon-copy');
          const iconCheck = document.getElementById('icon-check');
          const dataEl = document.getElementById('copy-data');
          const rawText = dataEl ? JSON.parse(dataEl.textContent) : "";

          btn.addEventListener('click', async function(e) {{
            e.preventDefault();
            let success = false;
            try {{
              if (window.parent && window.parent.navigator && window.parent.navigator.clipboard && window.parent.navigator.clipboard.writeText) {{
                await window.parent.navigator.clipboard.writeText(rawText);
                success = true;
              }} else if (navigator.clipboard && navigator.clipboard.writeText) {{
                await navigator.clipboard.writeText(rawText);
                success = true;
              }}
            }} catch (err) {{}}

            if (!success) {{
              try {{
                const ta = document.createElement('textarea');
                ta.value = rawText;
                ta.style.position = 'fixed';
                ta.style.left = '-9999px';
                ta.style.top = '-9999px';
                document.body.appendChild(ta);
                ta.focus();
                ta.select();
                success = document.execCommand('copy');
                ta.remove();
              }} catch (err2) {{}}
            }}

            if (success) {{
              btn.classList.add('copied');
              iconCopy.style.display = 'none';
              iconCheck.style.display = 'inline-block';
              setTimeout(function() {{
                btn.classList.remove('copied');
                iconCopy.style.display = 'inline-block';
                iconCheck.style.display = 'none';
              }}, 1600);
            }}
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=42)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────────────────────────────────────
for _k, _v in [
    ("access_token",        None),
    ("username",            None),
    ("messages",            []),
    ("chat_history",        []),
    ("k_chunks",            5),
    ("page",                "chat"),   # "chat" | "ingest"
    ("ingest_session_id",   None),     # UUID for current ingest session
    ("ingest_corpus_label", ""),       # user-defined name for the current ingest session
    ("ingest_sources",      []),       # list of {url, title, n_chunks, status}
    ("ingest_new_session_notice", False),  # show confirmation after new session
    ("active_session_id",   None),
    ("_prev_corpus_id",     None),     # tracks last active corpus to detect switches
    ("_edit_msg_idx",       None),     # index of user message being edited
    ("auth_tab",            "sign_in"), # "sign_in" | "create_account"
    ("registered_username", ""),        # pre-fill username after successful registration
    ("_regen_query",        None),
    ("_edit_query",         None),
    ("login_error",         None),
    ("login_notice",        None),
    ("register_error",      None),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# Keep chat_history aliased to canonical messages
if not st.session_state.get("messages") and st.session_state.get("chat_history"):
    st.session_state["messages"] = st.session_state["chat_history"]
st.session_state["chat_history"] = st.session_state["messages"]


# ─────────────────────────────────────────────────────────────────────────────
# AUTH HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def do_login(username: str, password: str) -> bool:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/auth/login",
            data={"username": username, "password": password},
            timeout=10,
        )
        if resp.status_code == 200:
            token = resp.json().get("access_token")
            if not token:
                st.session_state["login_error"] = "Invalid response from server: missing access token."
                return False
            st.session_state["access_token"] = token
            # Extract canonical username from JWT sub claim
            try:
                payload_b64 = token.split(".")[1]
                payload_b64 += "=" * ((4 - len(payload_b64) % 4) % 4)
                payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
                canonical_user = payload.get("sub", username)
            except Exception:
                canonical_user = username
            st.session_state["username"]      = canonical_user
            st.session_state["login_error"]   = None
            return True
        elif resp.status_code == 401:
            st.session_state["login_error"] = "Invalid username or password."
            return False
        elif resp.status_code >= 500:
            st.session_state["login_error"] = f"Server error ({resp.status_code}). Please try again later."
            return False
        else:
            st.session_state["login_error"] = _parse_error_detail(resp, "Invalid username or password.")
            return False
    except Exception as e:
        st.session_state["login_error"] = f"Cannot reach backend: {e}"
        return False


def do_logout(notice: str | None = None):
    # Purge user's ephemeral custom sessions from the database
    token = st.session_state.get("access_token")
    if token:
        try:
            requests.delete(
                f"{API_BASE_URL}/sessions/cleanup",
                headers={"Authorization": f"Bearer {token}"},
                timeout=5,
            )
        except Exception as e:
            print(f"[UI] Error cleaning up ephemeral sessions on logout: {e}", flush=True)

        invalidate_corpus_caches()
    for k in ("access_token", "username", "messages", "chat_history", "ingest_sources", "ingest_session_id", "active_session_id"):
        st.session_state[k] = None if k not in ("messages", "chat_history", "ingest_sources") else ([] if k != "ingest_session_id" else None)
    st.session_state["ingest_corpus_label"] = ""
    st.session_state["ingest_new_session_notice"] = False
    st.session_state["auth_tab"] = "sign_in"
    st.session_state["registered_username"] = ""
    st.session_state["register_error"] = None
    st.session_state["reset_step"] = 1
    st.session_state["reset_identifier"] = ""
    st.session_state["reset_question"] = ""
    st.session_state["reset_error"] = None
    st.session_state["_regen_query"] = None
    st.session_state["_edit_query"] = None
    st.session_state["_edit_msg_idx"] = None
    st.session_state["_prev_corpus_id"] = None
    if notice:
        st.session_state["login_notice"] = notice
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# AUTH GATE — must fire before sidebar or any data-loading
# Nothing below this block executes for unauthenticated users.
# ─────────────────────────────────────────────────────────────────────────────
is_authed = bool(st.session_state.get("access_token"))

if not is_authed:
    _, col, _ = st.columns([1, 1.8, 1])
    with col:
        if st.session_state.get("login_notice"):
            st.info(st.session_state.pop("login_notice"))

        auth_tab = st.session_state.get("auth_tab", "sign_in")

        st.markdown('<div class="login-wrap">', unsafe_allow_html=True)

        if auth_tab in ("sign_in", "create_account"):
            # Tab toggle buttons at top of the auth area
            col_tab1, col_tab2 = st.columns(2)
            with col_tab1:
                if st.button(
                    "Sign in",
                    key="tab_signin",
                    type="primary" if auth_tab == "sign_in" else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["auth_tab"] = "sign_in"
                    st.session_state["login_error"] = None
                    st.session_state["register_error"] = None
                    st.rerun()
            with col_tab2:
                if st.button(
                    "Create account",
                    key="tab_create_account",
                    type="primary" if auth_tab == "create_account" else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["auth_tab"] = "create_account"
                    st.session_state["login_error"] = None
                    st.session_state["register_error"] = None
                    st.rerun()

            st.markdown('<div style="height:0.4rem"></div>', unsafe_allow_html=True)

        if auth_tab == "sign_in":
            with st.form("login_form", clear_on_submit=False):
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.9rem;">
                  <img src="{LOGO_DATA_URI}" alt="Kora" style="height:38px;width:auto;object-fit:contain;" />
                  <span style="font-weight:700;font-size:1.35rem;color:var(--text);letter-spacing:-0.02em;">Kora</span>
                </div>
                <div class="login-heading">Sign in</div>
                <div class="login-sub">Hybrid retrieval over your documents.</div>
                """, unsafe_allow_html=True)

                prefill_user = st.session_state.get("registered_username", "")
                username_in = st.text_input("Username or Email", placeholder="name@company.com", value=prefill_user)
                password_in = st.text_input("Password", placeholder="Enter your password", type="password", value="")

                st.markdown("""
                <div class="jwt-note">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
                  JWT-secured session
                </div>
                """, unsafe_allow_html=True)

                submitted = st.form_submit_button("Sign in →", use_container_width=True, type="primary")

                if submitted:
                    if do_login(username_in, password_in):
                        st.session_state["registered_username"] = ""
                        st.rerun()

            if st.session_state.get("login_error"):
                st.markdown(
                    f'<div class="inline-error" style="margin-top:0.75rem;padding:0.6rem 0.85rem;background:var(--error-bg);border:1px solid rgba(248,113,113,0.25);border-radius:var(--radius-sm);">✕ {st.session_state["login_error"]}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div style="text-align:center;margin-top:0.75rem;">', unsafe_allow_html=True)
            if st.button("Forgot password?", key="btn_forgot_pw", use_container_width=True):
                st.session_state["auth_tab"] = "reset_password"
                st.session_state["reset_step"] = 1
                st.session_state["reset_identifier"] = username_in.strip() if 'username_in' in locals() and username_in else ""
                st.session_state["reset_question"] = ""
                st.session_state["reset_error"] = None
                st.session_state["login_error"] = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        elif auth_tab == "create_account":
            with st.form("register_form", clear_on_submit=False):
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.9rem;">
                  <img src="{LOGO_DATA_URI}" alt="Kora" style="height:38px;width:auto;object-fit:contain;" />
                  <span style="font-weight:700;font-size:1.35rem;color:var(--text);letter-spacing:-0.02em;">Kora</span>
                </div>
                <div class="login-heading">Create account</div>
                <div class="login-sub">Get started with isolated document search.</div>
                """, unsafe_allow_html=True)

                reg_fullname = st.text_input("Full name (optional)", placeholder="Jane Doe")
                reg_email = st.text_input("Email", placeholder="name@company.com")
                reg_username = st.text_input("Username", placeholder="janedoe")
                reg_password = st.text_input("Password", placeholder="At least 8 characters", type="password")
                reg_confirm = st.text_input("Confirm password", placeholder="Repeat your password", type="password")
                reg_sec_q = st.text_input("Security question", placeholder="e.g. What was your first pet's name?")
                reg_sec_a = st.text_input("Security answer", placeholder="Your answer")

                st.markdown("""
                <div class="jwt-note">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
                  BCrypt-hashed &amp; JWT-secured
                </div>
                """, unsafe_allow_html=True)

                reg_submitted = st.form_submit_button("Create account →", use_container_width=True, type="primary")

                if reg_submitted:
                    fn = reg_fullname.strip() or None
                    em = reg_email.strip().lower()
                    un = reg_username.strip()
                    pw = reg_password
                    cpw = reg_confirm
                    sq = reg_sec_q.strip()
                    sa = reg_sec_a.strip()

                    if not em or "@" not in em or "." not in em:
                        st.session_state["register_error"] = "Invalid email format."
                        st.rerun()
                    elif not un:
                        st.session_state["register_error"] = "Please choose a username."
                        st.rerun()
                    elif len(pw) < 8:
                        st.session_state["register_error"] = "Password must be at least 8 characters long."
                        st.rerun()
                    elif pw != cpw:
                        st.session_state["register_error"] = "Passwords do not match."
                        st.rerun()
                    elif not sq:
                        st.session_state["register_error"] = "Please provide a security question."
                        st.rerun()
                    elif not sa:
                        st.session_state["register_error"] = "Please provide a security answer."
                        st.rerun()
                    else:
                        try:
                            resp = requests.post(
                                f"{API_BASE_URL}/auth/register",
                                json={
                                    "full_name": fn,
                                    "email": em,
                                    "username": un,
                                    "password": pw,
                                    "security_question": sq,
                                    "security_answer": sa,
                                },
                                timeout=10,
                            )
                            if resp.status_code == 201:
                                st.session_state["auth_tab"] = "sign_in"
                                st.session_state["registered_username"] = un
                                st.session_state["login_notice"] = "Account created — you can now sign in."
                                st.session_state["register_error"] = None
                                st.session_state["login_error"] = None
                                st.rerun()
                            elif resp.status_code in (400, 409):
                                err_msg = _parse_error_detail(resp, "Registration failed.")
                                st.session_state["register_error"] = err_msg
                                st.rerun()
                            else:
                                err_msg = _parse_error_detail(resp, f"Registration failed ({resp.status_code}).")
                                st.session_state["register_error"] = err_msg
                                st.rerun()
                        except Exception as exc:
                            st.session_state["register_error"] = f"Cannot reach backend: {exc}"
                            st.rerun()

            if st.session_state.get("register_error"):
                st.markdown(
                    f'<div class="inline-error" style="margin-top:0.75rem;padding:0.6rem 0.85rem;background:var(--error-bg);border:1px solid rgba(248,113,113,0.25);border-radius:var(--radius-sm);">✕ {st.session_state["register_error"]}</div>',
                    unsafe_allow_html=True,
                )

        elif auth_tab == "reset_password":
            step = st.session_state.get("reset_step", 1)
            with st.form("reset_password_form", clear_on_submit=False):
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.9rem;">
                  <img src="{LOGO_DATA_URI}" alt="Kora" style="height:38px;width:auto;object-fit:contain;" />
                  <span style="font-weight:700;font-size:1.35rem;color:var(--text);letter-spacing:-0.02em;">Kora</span>
                </div>
                <div class="login-heading">Reset password</div>
                <div class="login-sub">{"Step 1: Enter your username or email" if step == 1 else "Step 2: Answer security question"}</div>
                """, unsafe_allow_html=True)

                if step == 1:
                    reset_ident = st.text_input(
                        "Username or email",
                        placeholder="username or name@company.com",
                        value=st.session_state.get("reset_identifier", ""),
                    )
                    st.markdown('<div style="height:0.25rem"></div>', unsafe_allow_html=True)
                    submit_btn = st.form_submit_button("Continue →", use_container_width=True, type="primary")

                    if submit_btn:
                        val = reset_ident.strip()
                        if not val:
                            st.session_state["reset_error"] = "Please enter your username or email."
                            st.rerun()
                        else:
                            try:
                                resp = requests.get(
                                    f"{API_BASE_URL}/auth/security-question",
                                    params={"identifier": val},
                                    timeout=10,
                                )
                                if resp.status_code == 200:
                                    st.session_state["reset_identifier"] = val
                                    st.session_state["reset_question"] = resp.json().get("question", "")
                                    st.session_state["reset_step"] = 2
                                    st.session_state["reset_error"] = None
                                    st.rerun()
                                else:
                                    detail = _parse_error_detail(resp, "Account not found or no security question set.")
                                    st.session_state["reset_error"] = detail
                                    st.rerun()
                            except Exception as exc:
                                st.session_state["reset_error"] = f"Cannot reach backend: {exc}"
                                st.rerun()
                else:  # step == 2
                    q_text = st.session_state.get("reset_question", "")
                    st.markdown(f"""
                    <div style="margin-bottom:0.8rem;padding:0.75rem 0.9rem;background:var(--surface2);border-radius:var(--radius-sm);border:1px solid var(--border);">
                      <div style="font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:var(--text3);margin-bottom:0.2rem;">Security Question</div>
                      <div style="font-size:0.92rem;color:var(--text);font-weight:500;">{q_text}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    ans_in = st.text_input("Security answer", placeholder="Your answer")
                    new_pw_in = st.text_input("New password", placeholder="At least 8 characters", type="password")
                    confirm_pw_in = st.text_input("Confirm new password", placeholder="Repeat your new password", type="password")

                    submit_btn = st.form_submit_button("Reset password →", use_container_width=True, type="primary")

                    if submit_btn:
                        ans = ans_in.strip()
                        pw = new_pw_in
                        cpw = confirm_pw_in

                        if not ans:
                            st.session_state["reset_error"] = "Please provide your security answer."
                            st.rerun()
                        elif len(pw) < 8:
                            st.session_state["reset_error"] = "Password must be at least 8 characters long."
                            st.rerun()
                        elif pw != cpw:
                            st.session_state["reset_error"] = "Passwords do not match."
                            st.rerun()
                        else:
                            try:
                                resp = requests.post(
                                    f"{API_BASE_URL}/auth/reset-password",
                                    json={
                                        "identifier": st.session_state.get("reset_identifier", ""),
                                        "security_answer": ans,
                                        "new_password": pw,
                                    },
                                    timeout=10,
                                )
                                if resp.status_code == 200:
                                    ident = st.session_state.get("reset_identifier", "")
                                    st.session_state["auth_tab"] = "sign_in"
                                    st.session_state["registered_username"] = ident
                                    st.session_state["login_notice"] = "Password reset successfully! Please sign in with your new password."
                                    st.session_state["reset_step"] = 1
                                    st.session_state["reset_identifier"] = ""
                                    st.session_state["reset_question"] = ""
                                    st.session_state["reset_error"] = None
                                    st.session_state["login_error"] = None
                                    st.rerun()
                                else:
                                    detail = _parse_error_detail(resp, "Incorrect answer or password reset failed.")
                                    st.session_state["reset_error"] = detail
                                    st.rerun()
                            except Exception as exc:
                                st.session_state["reset_error"] = f"Cannot reach backend: {exc}"
                                st.rerun()

            if st.session_state.get("reset_error"):
                st.markdown(
                    f'<div class="inline-error" style="margin-top:0.75rem;padding:0.6rem 0.85rem;background:var(--error-bg);border:1px solid rgba(248,113,113,0.25);border-radius:var(--radius-sm);">✕ {st.session_state["reset_error"]}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div style="text-align:center;margin-top:0.8rem;">', unsafe_allow_html=True)
            if st.button("← Back to sign in", key="btn_back_signin", use_container_width=True):
                st.session_state["auth_tab"] = "sign_in"
                st.session_state["reset_step"] = 1
                st.session_state["reset_identifier"] = ""
                st.session_state["reset_question"] = ""
                st.session_state["reset_error"] = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    st.stop()  # Nothing below renders for unauthenticated users — sidebar included.



# ─────────────────────────────────────────────────────────────────────────────
# LOAD SHARED DATA  (only reached when is_authed == True)
# ─────────────────────────────────────────────────────────────────────────────
_base_corpora          = load_base_corpora()
_grounding_papers      = load_grounding_sessions()
_grounding_chunk_counts = get_grounding_chunk_counts()
_grounding_ids         = set(m["session_id"] for m in _grounding_papers.values())
_custom_sessions = load_custom_sessions(
    tuple(sorted(_grounding_ids)),
    st.session_state.get("access_token"),
    st.session_state.get("username"),
    st.session_state.get("ingest_session_id"),
    tuple(tuple(sorted(source.items())) for source in st.session_state.get("ingest_sources", [])),
    st.session_state.get("ingest_corpus_label", ""),
)
_eval                  = load_eval_results()
_groq_mode             = os.getenv("GROQ_ACTIVE_MODE", "dev")
_model_label           = "gpt-oss-120b · demo" if _groq_mode == "demo" else "gpt-oss-20b · dev"

# Build session options (label → session_id)
# 1. Base / Ingested corpora (e.g. SciFact) appear at the top
_session_options: dict[str, str | None] = {}
for cat, cinfo in _base_corpora.items():
    _session_options[cinfo["label"]] = None

# 2. Grounding papers (from eval/session_map.json) — only show if actually seeded in DB
for cite_key, meta in _grounding_papers.items():
    sid     = meta["session_id"]
    n_in_db = _grounding_chunk_counts.get(sid, 0)
    if n_in_db == 0:
        continue  # paper not seeded in this DB — skip entirely
    t     = meta.get("title", cite_key)
    short = t[:38] + "…" if len(t) > 38 else t
    _session_options[f"Paper: {short} ({cite_key}) · {n_in_db} chk"] = sid

# 3. Custom user-uploaded sessions
for sid, cm in _custom_sessions.items():
    lbl = f"Custom: {cm['label']}"
    if lbl in _session_options:
        lbl = f"Custom: {cm['label']} · {sid[:4]}"
    _session_options[lbl] = sid

_option_labels = list(_session_options.keys())

# ── Corpus selection: selectbox is the single source of truth.
_corpus_override = st.session_state.pop("_corpus_override", None)

current_sel = st.session_state.get("active_corpus_selection")
current_sid = st.session_state.get("active_session_id")

# If no selection, or stored selection is stale/invalid, or stored selection points
# to an unseeded paper while an ingested corpus is available:
if (
    "active_corpus_selection" not in st.session_state
    or current_sel not in _option_labels
    or (current_sid and _grounding_chunk_counts.get(current_sid, 0) == 0 and _base_corpora)
):
    _first_label = None
    if "active_session_id" in st.session_state:
        for _lbl, _sid in _session_options.items():
            if _sid == st.session_state["active_session_id"]:
                _first_label = _lbl
                break
    if not _first_label and _option_labels:
        _first_label = _option_labels[0]
        st.session_state["active_session_id"] = _session_options[_first_label]
    if _first_label:
        st.session_state["active_corpus_selection"] = _first_label

elif _corpus_override and _corpus_override in _option_labels:
    st.session_state["active_corpus_selection"] = _corpus_override
    st.session_state["active_session_id"] = _session_options[_corpus_override]

# Safe default index for the selectbox
if st.session_state.get("active_corpus_selection") in _option_labels:
    _default_index = _option_labels.index(st.session_state["active_corpus_selection"])
else:
    _default_index = 0

active_session_id = None
selected_label = _option_labels[_default_index] if _option_labels else "Default"
_headers = {"Authorization": f"Bearer {st.session_state['access_token']}"}

with st.sidebar:
    # Wordmark
    st.markdown(f"""
    <div class="wordmark">
      <img src="{LOGO_DATA_URI}" alt="Kora" style="height:26px;width:auto;object-fit:contain;" />
      <span>Kora</span>
    </div>
    """, unsafe_allow_html=True)

    # Nav - 2x2 icon-only grid
    page = st.session_state["page"]
    st.markdown('<div class="section-label">Navigation</div>', unsafe_allow_html=True)

    _nav_col1, _nav_col2 = st.columns(2, gap="small")
    with _nav_col1:
        if st.button(" ", key="nav_chat", help="Chat",
                     type="primary" if page == "chat" else "secondary"):
            st.session_state["page"] = "chat"
            st.rerun()
    with _nav_col2:
        if st.button(" ", key="nav_ingest", help="Add Sources",
                     type="primary" if page == "ingest" else "secondary"):
            st.session_state["page"] = "ingest"
            st.rerun()

    _nav_col3, _nav_col4 = st.columns(2, gap="small")
    with _nav_col3:
        if st.button(" ", key="nav_hist", help="Chat History",
                     type="primary" if page == "history" else "secondary"):
            st.session_state["page"] = "history"
            st.rerun()
    with _nav_col4:
        if st.button(" ", key="nav_prof", help="Profile",
                     type="primary" if page == "profile" else "secondary"):
            st.session_state["page"] = "profile"
            st.rerun()

    st.markdown('<hr/>', unsafe_allow_html=True)

    # ── Corpus badge
    st.markdown('<div class="section-label">Corpus</div>', unsafe_allow_html=True)
    selected_label = st.selectbox(
        "Active session",
        options=_option_labels,
        index=_default_index,
        key="active_corpus_selection",
        label_visibility="collapsed",
    )
    active_session_id = _session_options.get(selected_label)
    st.session_state["active_session_id"] = active_session_id

    # ── Auto-clear chat when user switches to a different corpus
    _prev = st.session_state.get("_prev_corpus_id")
    if _prev is not None and active_session_id != _prev:
        st.session_state["messages"] = []
        st.session_state["chat_history"] = []
        st.session_state["_corpus_switched_notice"] = True
    st.session_state["_prev_corpus_id"] = active_session_id

    is_grounding = active_session_id in _grounding_ids if active_session_id else False
    if active_session_id:
        badge_text = f"Session · {active_session_id[:6]}…"
    elif "scifact" in selected_label.lower():
        badge_text = "Corpus · SciFact"
    else:
        badge_text = "Base Corpus"
    st.markdown(f'<div class="badge badge-accent" style="margin:.3rem 0 .6rem;">{badge_text}</div>', unsafe_allow_html=True)

    if not is_grounding and active_session_id:
        if st.button("🗑 Delete this session", key="del_sidebar_custom_session", help="Permanently delete this custom session"):
            del_resp = requests.delete(
                f"{API_BASE_URL}/sessions/{active_session_id}",
                headers=_headers,
                timeout=30,
            )
            if del_resp.status_code == 200:
                invalidate_corpus_caches()
                st.session_state["active_session_id"] = None
                if "active_corpus_selection" in st.session_state:
                    del st.session_state["active_corpus_selection"]
                st.rerun()
            elif del_resp.status_code == 401:
                do_logout("Session expired. Please sign in again.")
            else:
                err_msg = _parse_error_detail(del_resp, f"Failed ({del_resp.status_code})")
                st.error(f"Failed to delete session: {err_msg}")

    # ── Model badge (visible to all)
    st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="badge badge-muted" style="margin:.3rem 0 .6rem;">🤖 {_model_label}</div>', unsafe_allow_html=True)

    st.markdown('<hr/>', unsafe_allow_html=True)

    # ── Eval stats (metric-card grid - visible to all)
    st.markdown('<div class="section-label">Evaluation</div>', unsafe_allow_html=True)
    p5        = _eval.get("p5_retrieval")
    p6        = _eval.get("p6_session")
    _as_of    = _eval.get("as_of")
    _errs     = _eval.get("errors", [])

    # Helper: renders a metric card, or an amber "unavailable" card if the
    # value is the _MISSING sentinel or None.  Never shows 0.00 for a missing
    # metric — that would be indistinguishable from a real zero result.
    def _metric_card(label: str, value, fmt: str = "{}") -> str:
        if value is _MISSING or value is None:
            return (
                f'<div class="metric-card" style="border-color:var(--amber-border);background:var(--amber-bg);">'
                f'<div class="metric-val" style="font-size:0.85rem;color:var(--amber);">N/A</div>'
                f'<div class="metric-lbl">{label}</div>'
                f'</div>'
            )
        return (
            f'<div class="metric-card">'
            f'<div class="metric-val">{fmt.format(value)}</div>'
            f'<div class="metric-lbl">{label}</div>'
            f'</div>'
        )

    if p5 or p6 or _errs:
        # Build the four summary cards
        r5_val      = p5["post"]["recall"]              if p5 else None
        ndcg_val    = p5["post"]["ndcg"]                if p5 else None
        faith_val   = p6["answered_faithfulness"]       if p6 else None  # may be _MISSING
        refusal_val = p6["refusal_rate"]                if p6 else None

        cards_html = (
            _metric_card("Recall@5",    r5_val,      "{:.2f}") +
            _metric_card("nDCG@5",      ndcg_val,    "{:.2f}") +
            _metric_card("Faithfulness", faith_val,  "{:.2f}") +
            _metric_card("Refusal rate", refusal_val,"{:.0%}")
        )

        st.markdown(
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.4rem;margin:.3rem 0 .35rem;">'
            + cards_html +
            '</div>',
            unsafe_allow_html=True,
        )

        # ── Staleness timestamp
        if _as_of:
            st.markdown(
                f'<div style="font-size:0.70rem;color:var(--text3);margin-bottom:.5rem;">'
                f'⏱ Eval as of {_as_of}</div>',
                unsafe_allow_html=True,
            )

        # ── Baseline caption
        st.caption(
            "Cards show earlier baselines on other corpora (FastAPI-docs retrieval, grounding-paper faithfulness), not SciFact. "
            "SciFact retrieval results: see report."
        )

        # ── Warning banner when any file failed to load
        if _errs:
            errs_joined = " · ".join(_errs)
            st.markdown(
                f'<div class="badge badge-amber" style="width:100%;box-sizing:border-box;'
                f'margin-bottom:.5rem;white-space:normal;line-height:1.4;">'
                f'⚠ Eval data partially unavailable — {errs_joined}</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Full benchmark", expanded=False):
            if p5:
                st.markdown("**Earlier work: P5 retrieval · 25 queries**")
                st.markdown(f"""
                <table class="eval-tbl">
                  <thead><tr><th>Metric</th><th>Pre</th><th>Post</th></tr></thead>
                  <tbody>
                    <tr><td>Recall@5</td><td class="num">{p5['pre']['recall']:.1%}</td><td class="num">{p5['post']['recall']:.1%}</td></tr>
                    <tr><td>MRR</td>    <td class="num">{p5['pre']['mrr']:.3f}</td>    <td class="num">{p5['post']['mrr']:.3f}</td></tr>
                    <tr><td>nDCG@5</td> <td class="num">{p5['pre']['ndcg']:.3f}</td>   <td class="num">{p5['post']['ndcg']:.3f}</td></tr>
                  </tbody>
                </table>
                """, unsafe_allow_html=True)
            if p6:
                faith_display = (
                    f"{p6['answered_faithfulness']:.3f}"
                    if p6["answered_faithfulness"] is not _MISSING
                    else '<span style="color:var(--amber);">N/A — no answered positive pairs</span>'
                )
                st.markdown("**Earlier work: P6 session eval · 19 pairs**")
                st.markdown(f"""
                <table class="eval-tbl">
                  <thead><tr><th>Metric</th><th>Value</th></tr></thead>
                  <tbody>
                    <tr><td>Pos answered</td><td class="num">{p6['pos_answered']}/{p6['n_positive']}</td></tr>
                    <tr><td>Faithfulness (answered)</td><td class="num">{faith_display}</td></tr>
                    <tr><td>Blended faithfulness</td><td class="num">{p6['blended_faithfulness']:.3f}</td></tr>
                    <tr><td>Neg refusal rate</td><td class="num">{p6['refusal_rate']:.0%}</td></tr>
                  </tbody>
                </table>
                """, unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="badge badge-amber" style="width:100%;box-sizing:border-box;white-space:normal;line-height:1.4;margin:.3rem 0 .6rem;">'
            '⚠ Eval data unavailable — run the eval scripts to generate results</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr/>', unsafe_allow_html=True)
    k_val = st.slider("Top-K chunks", 1, 10, st.session_state["k_chunks"], help="Candidates before reranking.")
    st.session_state["k_chunks"] = k_val

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["chat_history"] = []
        st.rerun()

    # Custom session delete
    if not is_grounding and active_session_id in _custom_sessions:
        c_info    = _custom_sessions[active_session_id]
        del_key   = f"confirm_del_{active_session_id}"
        if not st.session_state.get(del_key):
            if st.button("Delete session", use_container_width=True):
                st.session_state[del_key] = True; st.rerun()
        else:
            st.warning(f"Delete '{c_info['title']}' ({c_info['chunk_count']} chunks)?")
            ca, cb = st.columns(2)
            with ca:
                if st.button("Confirm", type="primary", use_container_width=True):
                    resp = requests.delete(f"{API_BASE_URL}/sessions/{active_session_id}", headers=_headers, timeout=30)
                    if resp.status_code == 200:
                        invalidate_corpus_caches()
                        st.session_state[del_key] = False
                        if st.session_state.get("active_session_id") == active_session_id:
                            st.session_state["active_session_id"] = None
                        if st.session_state.get("ingest_session_id") == active_session_id:
                            st.session_state["ingest_session_id"] = None
                            st.session_state["ingest_sources"] = []
                        st.rerun()
                    elif resp.status_code == 401:
                        do_logout("Session expired. Please sign in again.")
                    else:
                        err_msg = _parse_error_detail(resp, f"Failed ({resp.status_code})")
                        st.error(f"Failed to delete session: {err_msg}")
            with cb:
                if st.button("Cancel", use_container_width=True):
                    st.session_state[del_key] = False; st.rerun()

    st.markdown('<hr/>', unsafe_allow_html=True)
    if st.button(f"Sign out ({st.session_state['username']})", use_container_width=True):
        do_logout()




# ─────────────────────────────────────────────────────────────────────────────
# ██ CHAT PAGE
# ─────────────────────────────────────────────────────────────────────────────
if is_authed and st.session_state["page"] == "chat":

    # Header
    st.markdown(f"""
    <div style="display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:.5rem;">
      <div>
        <h1 style="font-size:1.5rem;font-weight:700;color:var(--text);margin:0 0 .2rem;">Chat</h1>
        <div style="display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;">
          <span class="badge badge-accent">{selected_label[:45]}{'…' if len(selected_label)>45 else ''}</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Chat history
    REFUSAL_PHRASES = [
        "don't have enough information", "do not have enough information",
        "not have enough information", "insufficient information",
        "no relevant information",
    ]

    # Show a one-shot notice when chat was auto-cleared due to a corpus switch
    if st.session_state.pop("_corpus_switched_notice", False):
        short = (selected_label or "")[:50]
        st.info(f"🔄 Switched to **{short}** — chat history cleared for a fresh start.")

    for msg_idx, msg in enumerate(st.session_state["messages"]):
        role = msg.get("role", "assistant")
        avatar = _AVATAR_USER if role == "user" else _AVATAR_BOT
        with st.chat_message(role, avatar=avatar):
            if role == "user":
                editing = st.session_state.get("_edit_msg_idx") == msg_idx
                if editing:
                    # ── Inline edit mode
                    edited_text = st.text_area(
                        "Edit your message",
                        value=msg["content"],
                        key=f"edit_ta_{msg_idx}",
                        height=80,
                        label_visibility="collapsed",
                    )
                    col_submit, col_cancel, _ = st.columns([0.18, 0.15, 0.67])
                    with col_submit:
                        if st.button("Submit", key=f"edit_submit_{msg_idx}", type="primary"):
                            new_text = edited_text.strip()
                            if new_text and new_text != msg["content"]:
                                # Update the user message and strip all messages after it
                                st.session_state["messages"][msg_idx]["content"] = new_text
                                st.session_state["messages"] = st.session_state["messages"][: msg_idx + 1]
                                st.session_state["chat_history"] = st.session_state["messages"]
                                st.session_state["_edit_query"] = new_text
                                st.session_state["_edit_idx"]   = msg_idx
                            st.session_state["_edit_msg_idx"] = None
                            st.rerun()
                    with col_cancel:
                        if st.button("Cancel", key=f"edit_cancel_{msg_idx}"):
                            st.session_state["_edit_msg_idx"] = None
                            st.rerun()
                else:
                    # ── Normal user message display
                    col_msg, col_edit = st.columns([0.93, 0.07])
                    with col_msg:
                        st.markdown(msg["content"])
                    with col_edit:
                        if st.button("✏", key=f"edit_btn_{msg_idx}", help="Edit this message"):
                            st.session_state["_edit_msg_idx"] = msg_idx
                            st.rerun()
            elif msg.get("is_refusal"):
                # Render the card first so the avatar aligns with it
                st.markdown(f"""
                <div class="refusal-notice">
                  <strong>Insufficient grounding</strong>
                  {msg["content"]}
                </div>
                """, unsafe_allow_html=True)
                # Copy button below, right-aligned
                col_ref_space, col_ref_copy = st.columns([0.92, 0.08])
                with col_ref_copy:
                    render_copy_button(msg["content"], key=f"copy_{msg_idx}")
            else:
                # Top-right action controls: Copy and Regenerate (icon-only)
                col_top_spacer, col_copy, col_regen = st.columns([0.86, 0.07, 0.07])
                with col_copy:
                    render_copy_button(msg["content"], key=f"copy_{msg_idx}")
                with col_regen:
                    if st.button("↺", key=f"regen_{msg_idx}", help="Regenerate answer"):
                        # Find the preceding user message
                        prev_user = None
                        for m in reversed(st.session_state["messages"][:msg_idx]):
                            if m["role"] == "user":
                                prev_user = m["content"]
                                break
                        if prev_user:
                            st.session_state["_regen_query"] = prev_user
                            st.session_state["_regen_idx"]   = msg_idx
                            st.rerun()

                st.markdown(msg["content"])

                # Grounding confidence badge (based on sources' rerank scores)
                sources = msg.get("sources", [])
                if sources:
                    scores  = [s.get("rerank_score", 0) for s in sources if s.get("rerank_score") is not None]
                    mean_sc = sum(scores) / len(scores) if scores else None
                    if mean_sc is not None:
                        if mean_sc >= 0.5:
                            conf_badge = '<span class="badge badge-success">✓ High grounding</span>'
                        else:
                            conf_badge = '<span class="badge badge-amber">⚠ Medium grounding</span>'
                        st.markdown(conf_badge, unsafe_allow_html=True)

                    # Source cards
                    cols = st.columns(min(len(sources), 3))
                    for i, s in enumerate(sources[:3]):
                        with cols[i]:
                            title       = s.get("doc_title") or s.get("filepath", "Unknown")
                            heading     = s.get("heading", "")
                            sc          = s.get("rerank_score")
                            ext_id      = s.get("external_id")
                            sc_text     = f"rerank {sc:.2f}" if sc is not None else ""
                            s2_url      = f"https://www.semanticscholar.org/paper/CorpusId:{ext_id}" if ext_id else ""
                            link_html   = (f'<a class="source-card-link" href="{s2_url}" '
                                           f'target="_blank" rel="noopener noreferrer">View paper ↗</a>') if s2_url else ""
                            st.markdown(f"""
                            <div class="source-card">
                              <div class="source-card-title">{_fmt_breadcrumb(title, heading)}</div>
                              <div class="source-card-meta">{sc_text}{(" · " + link_html) if link_html else ""}</div>
                            </div>
                            """, unsafe_allow_html=True)

                    if len(sources) > 3:
                        with st.expander(f"+ {len(sources)-3} more sources"):
                            for s in sources[3:]:
                                title   = s.get("doc_title") or s.get("filepath", "Unknown")
                                heading = s.get("heading", "")
                                sc      = s.get("rerank_score")
                                ext_id  = s.get("external_id")
                                s2_url  = f"https://www.semanticscholar.org/paper/CorpusId:{ext_id}" if ext_id else ""
                                link_html = (
                                    f' · <a class="source-card-link" href="{s2_url}" '
                                    f'target="_blank" rel="noopener noreferrer">View paper ↗</a>'
                                ) if s2_url else ""
                                breadcrumb = _fmt_breadcrumb(title, heading, title_max=999, heading_max=999)
                                sc_suffix  = f" — rerank {sc:.2f}" if sc else ""
                                st.markdown(
                                    f"**{breadcrumb}**{sc_suffix}{link_html}",
                                    unsafe_allow_html=True,
                                )

                # Backend caption
                if msg.get("generation_backend") and not msg.get("is_refusal"):
                    bname = "Groq Cloud"
                    st.caption(f"Generated via {bname}")

    # ── Chat input
    _STAGE_LABELS = {
        "retrieving": "Retrieving relevant sections",
        "reranking":  "Reranking candidates",
        "generating": "Generating answer",
    }

    def _run_query(query: str, regen_idx: int | None = None):
        with st.chat_message("assistant", avatar=_AVATAR_BOT):
            placeholder = st.empty()

            def _stage(s: str):
                placeholder.markdown(f"""
                <div class="stage-progress">
                  <div class="stage-dots"><span></span><span></span><span></span></div>
                  <span class="stage-label">{_STAGE_LABELS.get(s, s)}…</span>
                </div>
                """, unsafe_allow_html=True)

            try:
                resp = requests.post(
                    f"{API_BASE_URL}/query",
                    json={"query": query, "k": st.session_state["k_chunks"], "session_id": active_session_id},
                    headers=_headers, timeout=300, stream=True,
                )
                if resp.status_code == 401:
                    placeholder.empty()
                    do_logout("Session expired. Please sign in again.")
                    return

                elif resp.status_code != 200:
                    placeholder.empty()
                    st.error(f"Query failed ({resp.status_code}): {resp.text}")
                    return

                else:
                    for raw in resp.iter_lines():
                        if not raw:
                            continue
                        try:
                            ev = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        stage = ev.get("stage", "")
                        if stage in _STAGE_LABELS:
                            _stage(stage)

                        elif stage == "error":
                            placeholder.empty()
                            new_msg = {
                                "role": "assistant", "content": ev.get("detail", "Pipeline error"),
                                "sources": [], "is_refusal": False,
                            }
                            if regen_idx is not None and regen_idx < len(st.session_state["messages"]):
                                st.session_state["messages"][regen_idx] = new_msg
                            else:
                                st.session_state["messages"].append(new_msg)
                            st.rerun()

                        elif stage == "done":
                            placeholder.empty()
                            answer  = ev.get("answer") or ""
                            sources = ev.get("sources", [])
                            err     = ev.get("error")
                            backend = ev.get("generation_backend")

                            if err:
                                st.error(f"Generation error: {err}")
                                return

                            is_ref = any(p in answer.lower() for p in REFUSAL_PHRASES)
                            new_msg = {
                                "role": "assistant", "content": answer,
                                "sources": sources, "is_refusal": is_ref,
                                "generation_backend": backend,
                            }
                            if regen_idx is not None and regen_idx < len(st.session_state["messages"]):
                                st.session_state["messages"][regen_idx] = new_msg
                            else:
                                st.session_state["messages"].append(new_msg)
                            st.rerun()

            except Exception as e:
                placeholder.empty()
                st.error(f"Failed to connect to backend: {e}")

    # Handle regen trigger
    if st.session_state.get("_regen_query"):
        rq  = st.session_state.pop("_regen_query")
        ri  = st.session_state.pop("_regen_idx", None)
        _run_query(rq, regen_idx=ri)

    # Handle edit-and-resubmit trigger
    if st.session_state.get("_edit_query"):
        eq = st.session_state.pop("_edit_query")
        ei = st.session_state.pop("_edit_idx", None)
        # The assistant response will be appended right after the edited user message
        _run_query(eq, regen_idx=None)

    # Normal input
    user_query = st.chat_input("Ask about your documents…")
    if user_query:
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar=_AVATAR_USER):
            st.markdown(user_query)
        _run_query(user_query)


# ─────────────────────────────────────────────────────────────────────────────
# ██ INGEST PAGE
# ─────────────────────────────────────────────────────────────────────────────
elif is_authed and st.session_state["page"] == "ingest":

    st.markdown(f"""
    <h1 style="font-size:1.5rem;font-weight:700;color:var(--text);margin:0 0 .2rem;display:flex;align-items:center;gap:0.5rem;">
      {BEAKER_SVG}
      Add sources
    </h1>
    <p style="color:var(--text3);font-size:.9rem;margin-bottom:0.75rem;">
      Ingest research paper or documentation URLs into this session (up to 3 URLs). Kept isolated from other sessions.
    </p>
    """, unsafe_allow_html=True)

    # Ensure a session id exists for ingestion
    if not st.session_state["ingest_session_id"]:
        st.session_state["ingest_session_id"] = str(uuid.uuid4())
    ingest_sid = st.session_state["ingest_session_id"]

    # ── Row 1: New Session button + session ID chip
    col_new_btn, col_sid = st.columns([0.22, 0.78])
    with col_new_btn:
        if st.button("＋ New Session", key="btn_new_ingest_session", help="Start a new isolated topic / session", use_container_width=True):
            new_sid = str(uuid.uuid4())
            st.session_state["ingest_session_id"] = new_sid
            st.session_state["ingest_sources"] = []
            st.session_state["ingest_corpus_label"] = ""
            st.session_state["ingest_new_session_notice"] = True
            st.rerun()
    with col_sid:
        _corpus_label_preview = (st.session_state.get("ingest_corpus_label") or "").strip()
        st.markdown(
            f'<div style="display:flex;align-items:center;height:100%;gap:.5rem;padding-top:.35rem;">'
            f'<span class="badge badge-accent">Session ID: {ingest_sid[:8]}…</span>'
            + (f'<span class="badge badge-muted">📁 {_corpus_label_preview}</span>' if _corpus_label_preview else '')
            + '</div>',
            unsafe_allow_html=True,
        )

    # ── New session confirmation banner
    if st.session_state.get("ingest_new_session_notice"):
        st.session_state["ingest_new_session_notice"] = False
        short_sid = st.session_state["ingest_session_id"][:8]
        st.success(
            f"✓ New session started — ID: `{short_sid}…`  "
            f"Give it a name below and ingest your first source."
        )

    st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

    # ── Row 2: Corpus name input — full width, aligned with URL input below
    corpus_label_input = st.text_input(
        "Corpus name (optional)",
        value=st.session_state.get("ingest_corpus_label", ""),
        placeholder="e.g. 'ML Papers 2024', 'Customer Docs Q3'…",
        key="ingest_corpus_label_widget",
        help="Give this session a custom name that appears in the corpus dropdown.",
    )
    st.session_state["ingest_corpus_label"] = corpus_label_input

    # ── Row 3: URL ingest form (up to 3 URLs)
    with st.form("ingest_form", clear_on_submit=True):
        st.markdown("""
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
          <span style="font-size:0.83rem;font-weight:600;color:var(--text2);">Source URLs <span style="font-weight:400;color:var(--text3);">(one per line, up to 3)</span></span>
          <span class="badge badge-accent" style="font-size:0.72rem;padding:0.15rem 0.5rem;">Max 3 URLs</span>
        </div>
        """, unsafe_allow_html=True)
        urls_input = st.text_area(
            "Source URLs",
            placeholder="1. https://arxiv.org/abs/2307.09288\n2. https://arxiv.org/abs/2405.07437  (optional)\n3. https://en.wikipedia.org/wiki/... (optional)",
            label_visibility="collapsed",
            height=110,
            help="Enter up to 3 URLs to ingest into this session (one per line). Blank lines are ignored.",
        )
        ingest_submitted = st.form_submit_button("⬆ Ingest Sources", type="primary", use_container_width=True)

    if ingest_submitted:
        raw_lines = urls_input.splitlines() if urls_input else []
        urls_clean = [u.strip() for u in raw_lines if u.strip()]
        if not urls_clean:
            st.warning("Enter at least one URL above before submitting.")
        elif len(urls_clean) > 3:
            st.error(f"✕ Maximum 3 URLs allowed per ingestion (found {len(urls_clean)}). Please remove extra URLs.")
        else:
            # Optimistically add all to list as 'embedding'
            for u in urls_clean:
                st.session_state["ingest_sources"].append({"url": u, "title": u, "status": "embedding"})
            with st.spinner(f"Ingesting {len(urls_clean)} source{'s' if len(urls_clean) > 1 else ''}…"):
                try:
                    ingest_resp = requests.post(
                        f"{API_BASE_URL}/ingest",
                        json={"urls": urls_clean, "session_id": ingest_sid},
                        headers=_headers,
                        timeout=600,
                    )
                    if ingest_resp.status_code == 401:
                        # Token expired mid-session
                        do_logout("Session expired. Please sign in again.")
                    elif ingest_resp.status_code == 200:
                        invalidate_corpus_caches()
                        result = ingest_resp.json()
                        ingested = result.get("ingested", [])
                        failed   = result.get("failed", [])

                        # Process successfully ingested sources
                        for item in ingested:
                            item_url = item.get("url") or ""
                            for src in reversed(st.session_state["ingest_sources"]):
                                if src["status"] == "embedding" and (
                                    src["url"] == item_url
                                    or item_url.endswith(src["url"].split("://")[-1])
                                    or src["url"].endswith(item_url.split("://")[-1])
                                ):
                                    src["status"]   = "indexed"
                                    src["title"]    = item.get("title") or src["url"]
                                    src["n_chunks"] = item.get("n_chunks", 0)
                                    src["url"]      = item.get("url") or src["url"]
                                    break
                        if ingested:
                            st.session_state["active_session_id"] = ingest_sid

                        # Process failed sources
                        for failed_item in failed:
                            f_url = failed_item.get("url") or ""
                            err_msg = failed_item.get("error", "Unknown error")
                            err_type = failed_item.get("error_type", "")
                            if err_type == "already_exists":
                                st.session_state["ingest_sources"] = [
                                    s for s in st.session_state["ingest_sources"]
                                    if s["url"] != f_url and not (f_url and f_url in s["url"])
                                ]
                                st.warning(f"⚠ Already ingested: **{f_url}** is already in this session. Delete it first to re-ingest.")
                            else:
                                for src in reversed(st.session_state["ingest_sources"]):
                                    if src["status"] == "embedding" and (
                                        src["url"] == f_url
                                        or (f_url and f_url in src["url"])
                                    ):
                                        src["status"] = "error"
                                        src["error"]  = err_msg
                                        break
                        st.rerun()
                    else:
                        err_text = ingest_resp.text[:140]
                        for src in reversed(st.session_state["ingest_sources"]):
                            if src["status"] == "embedding":
                                src["status"] = "error"
                                src["error"]  = err_text
                        st.error(f"Ingest failed ({ingest_resp.status_code}): {_parse_error_detail(ingest_resp, err_text)}")
                except Exception as exc:
                    for src in reversed(st.session_state["ingest_sources"]):
                        if src["status"] == "embedding":
                            src["status"] = "error"
                            src["error"]  = str(exc)[:120]
                    st.error(f"Could not reach backend: {exc}")

    # ── Source list
    sources = st.session_state["ingest_sources"]
    if sources:
        st.markdown(f'<div class="section-label">Session sources · {len(sources)}</div>', unsafe_allow_html=True)

        for i, src in enumerate(sources):
            status   = src.get("status", "embedding")
            n_chunks = src.get("n_chunks")
            title    = src.get("title", src["url"])
            short    = title[:55] + "…" if len(title) > 55 else title
            err      = src.get("error", "")

            if status == "indexed":
                badge = '<span class="badge badge-success">✓ Indexed</span>'
                meta  = f"{n_chunks} chunks embedded" if n_chunks is not None else ""
            elif status == "embedding":
                badge = '<span class="badge badge-muted"><span class="stage-dots"><span></span><span></span><span></span></span> Embedding…</span>'
                meta  = "Embedding chunks…"
            else:
                badge = '<span class="badge badge-amber">✕ Error</span>'
                meta  = err[:60] if err else "Ingestion failed"

            # Row
            col_info, col_badge, col_del = st.columns([5, 2, 0.5])
            with col_info:
                st.markdown(f"""
                <div class="source-row">
                  <div class="source-row-icon">📄</div>
                  <div class="source-row-info">
                    <div class="source-row-name" title="{title}">{short}</div>
                    <div class="source-row-meta">{meta}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            with col_badge:
                st.markdown(f'<div style="padding:.65rem 0;">{badge}</div>', unsafe_allow_html=True)
            with col_del:
                if status == "indexed":
                    if st.button("🗑", key=f"del_src_{i}", help="Remove this source"):
                        # Call per-source delete endpoint
                        del_resp = requests.delete(
                            f"{API_BASE_URL}/sessions/{ingest_sid}/sources",
                            json={"source_url": src["url"]},
                            headers=_headers,
                            timeout=30,
                        )
                        if del_resp.status_code == 200:
                            invalidate_corpus_caches()
                            st.session_state["ingest_sources"].pop(i)
                            if not st.session_state["ingest_sources"] and st.session_state.get("active_session_id") == ingest_sid:
                                st.session_state["active_session_id"] = None
                            st.rerun()
                        elif del_resp.status_code == 401:
                            do_logout("Session expired. Please sign in again.")
                        else:
                            err_msg = _parse_error_detail(del_resp, f"Delete failed ({del_resp.status_code})")
                            st.error(f"Delete failed: {err_msg}")

        # ── "Go to chat" pill — only if at least one source is indexed
        indexed_count = sum(1 for s in sources if s["status"] == "indexed")
        if indexed_count > 0:
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("Go to chat →", type="primary"):
                # Build the label that load_custom_sessions will produce for this session
                user_label = (st.session_state.get("ingest_corpus_label") or "").strip()
                corpus_label = st.session_state.get("ingest_corpus_label", "").strip()
                first_src = next((s for s in st.session_state["ingest_sources"] if s.get("status") == "indexed"), None)
                first_title = corpus_label or (first_src.get("title") if first_src else None) or f"Session {ingest_sid[:8]}"
                total_chunks = sum(s.get("n_chunks", 0) for s in st.session_state["ingest_sources"] if s.get("status") == "indexed")
                expected_label = f"Custom: {first_title[:30]}{'…' if len(first_title) > 30 else ''} ({total_chunks} chunks)"

                st.session_state["page"] = "chat"
                st.session_state["active_session_id"] = ingest_sid
                # Signal to the corpus selector to programmatically switch to this label
                st.session_state["_corpus_override"] = expected_label
                # Remove stale widget key so the override is applied cleanly
                st.session_state.pop("active_corpus_selection", None)
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# ██ HISTORY PAGE
# ─────────────────────────────────────────────────────────────────────────────
elif is_authed and st.session_state["page"] == "history":

    st.markdown("""
    <h1 style="font-size:1.5rem;font-weight:700;color:var(--text);margin:0 0 .2rem;">
      Chat history
    </h1>
    <p style="color:var(--text3);font-size:.9rem;margin-bottom:1.25rem;">
      Browse your past queries, answers, and grounded citations grouped by session.
    </p>
    """, unsafe_allow_html=True)

    try:
        hist_resp = requests.get(
            f"{API_BASE_URL}/history?limit=100",
            headers=_headers,
            timeout=15,
        )
        if hist_resp.status_code == 401:
            do_logout("Session expired. Please sign in again.")
        elif hist_resp.status_code != 200:
            st.error(f"Failed to load chat history ({hist_resp.status_code}): {hist_resp.text}")
            history_data = []
        else:
            history_data = hist_resp.json().get("history", [])
    except Exception as e:
        st.error(f"Could not connect to backend: {e}")
        history_data = []

    if not history_data:
        st.markdown(
            '<div style="background:var(--surface);border:1px dashed var(--border2);border-radius:var(--radius-md);padding:3rem 2rem;text-align:center;color:var(--text3);font-size:0.95rem;">'
            '💬 No chat history yet — start a conversation to see it here.'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        # Group records by session_id / label (preserving newest activity first)
        from collections import OrderedDict
        grouped = OrderedDict()

        for item in history_data:
            s_key = item.get("session_id") or item.get("session_label") or "Base Corpus"
            if s_key not in grouped:
                # Resolve all distinct source URLs and title from session metadata if available
                cs = _custom_sessions.get(s_key, {})
                s_urls = list(cs.get("source_urls") or [])
                if not s_urls and item.get("source_url"):
                    s_urls = [u.strip() for u in item["source_url"].split(",") if u.strip()]

                s_label = cs.get("title") or item.get("session_label") or (f"Session {str(s_key)[:8]}" if item.get("session_id") else "Base Corpus")
                grouped[s_key] = {
                    "label": s_label,
                    "source_urls": s_urls,
                    "items": [],
                }
            grouped[s_key]["items"].append(item)

        # Render each session group
        for s_key, group in grouped.items():
            g_label = group["label"]
            g_sources = group["source_urls"]
            items = group["items"]
            count = len(items)

            with st.expander(f"📁 {g_label} · ({count} {'query' if count==1 else 'queries'})", expanded=True):
                if g_sources:
                    source_links = " &nbsp;·&nbsp; ".join(
                        f'<a href="{u}" target="_blank" style="color:var(--accent);text-decoration:none;">{u}</a>'
                        for u in g_sources
                    )
                    st.markdown(
                        f'<div style="font-size:0.8rem;color:var(--text3);margin-bottom:0.75rem;line-height:1.5;">'
                        f'🔗 Source{"s" if len(g_sources) > 1 else ""}: {source_links}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # Render entries within group chronologically
                for idx, entry in enumerate(items):
                    q_text = entry.get("query", "")
                    a_text = entry.get("answer", "")
                    ts_raw = entry.get("created_at", "")
                    ts_display = ts_raw[:19].replace("T", " ") if ts_raw else ""

                    st.markdown(f"**Q: {q_text}**")
                    if len(a_text) > 220:
                        st.markdown(f"A: {a_text[:220]}…")
                        with st.expander("Show full answer", expanded=False):
                            st.markdown(a_text)
                    else:
                        st.markdown(f"A: {a_text}")

                    st.caption(f"⏱ {ts_display}")
                    if idx < len(items) - 1:
                        st.markdown('<hr style="margin:0.6rem 0;opacity:0.3;"/>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██ PROFILE PAGE
# ─────────────────────────────────────────────────────────────────────────────
elif is_authed and st.session_state["page"] == "profile":

    st.markdown(f"""
    <h1 style="font-size:1.5rem;font-weight:700;color:var(--text);margin:0 0 .2rem;display:flex;align-items:center;gap:0.5rem;">
      {BEAKER_SVG}
      User Profile
    </h1>
    <p style="color:var(--text3);font-size:.9rem;margin-bottom:1.25rem;">
      Manage your account details and credentials.
    </p>
    """, unsafe_allow_html=True)

    # ── Fetch User Info
    user_info = None
    try:
        me_resp = requests.get(f"{API_BASE_URL}/auth/me", headers=_headers, timeout=10)
        if me_resp.status_code == 401:
            do_logout("Session expired. Please sign in again.")
        elif me_resp.status_code == 200:
            user_info = me_resp.json()
        else:
            st.error(f"Failed to fetch profile ({me_resp.status_code}): {me_resp.text}")
    except Exception as e:
        st.error(f"Could not connect to backend: {e}")

    if user_info:
        u_name = user_info.get("username", "")
        u_email = user_info.get("email") or "Not provided"
        u_full = user_info.get("full_name") or "Not provided"
        u_created = user_info.get("created_at", "")
        u_created_disp = u_created[:19].replace("T", " ") if u_created else ""

        # Profile Card
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-md);padding:1.5rem;margin-bottom:1.5rem;box-shadow:var(--shadow);">
          <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:1rem;">
            <div style="width:40px;height:40px;border-radius:50%;background:var(--accent-faint);color:var(--accent);display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.1rem;">
              {u_name[:1].upper()}
            </div>
            <div>
              <div style="font-weight:700;font-size:1.1rem;color:var(--text);">{u_full}</div>
              <div style="font-size:0.85rem;color:var(--text3);">@{u_name}</div>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;font-size:0.88rem;">
            <div><span style="color:var(--text3);">Email:</span> <strong style="color:var(--text);">{u_email}</strong></div>
            <div><span style="color:var(--text3);">Member since:</span> <strong style="color:var(--text);">{u_created_disp}</strong></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1])

        # ── Section 1: Change Password
        with col_left:
            st.markdown('<div class="section-label" style="font-size:0.95rem;font-weight:600;margin-bottom:0.6rem;">Change Password</div>', unsafe_allow_html=True)
            with st.form("form_change_password", clear_on_submit=True):
                curr_pwd = st.text_input("Current password", type="password", key="cp_curr")
                new_pwd = st.text_input("New password", type="password", placeholder="At least 8 characters", key="cp_new")
                confirm_pwd = st.text_input("Confirm new password", type="password", key="cp_conf")
                cp_submitted = st.form_submit_button("Update password →", type="primary", use_container_width=True)

            if cp_submitted:
                if not curr_pwd:
                    st.markdown('<div class="inline-error" style="margin-top:0.5rem;">✕ Please enter your current password.</div>', unsafe_allow_html=True)
                elif len(new_pwd) < 8:
                    st.markdown('<div class="inline-error" style="margin-top:0.5rem;">✕ Password must be at least 8 characters long.</div>', unsafe_allow_html=True)
                elif new_pwd != confirm_pwd:
                    st.markdown('<div class="inline-error" style="margin-top:0.5rem;">✕ New passwords do not match.</div>', unsafe_allow_html=True)
                else:
                    try:
                        chg_resp = requests.post(
                            f"{API_BASE_URL}/auth/change-password",
                            json={"current_password": curr_pwd, "new_password": new_pwd},
                            headers=_headers,
                            timeout=10,
                        )
                        if chg_resp.status_code == 200:
                            st.success("✓ Password updated successfully.")
                        else:
                            err_det = _parse_error_detail(chg_resp, "Failed to change password.")
                            if chg_resp.status_code == 401 and ("expired" in err_det.lower() or "token" in err_det.lower()):
                                do_logout("Session expired. Please sign in again.")
                            else:
                                st.markdown(f'<div class="inline-error" style="margin-top:0.5rem;">✕ {err_det}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Could not connect to backend: {e}")

        # ── Section 2: Delete Account
        with col_right:
            st.markdown('<div class="section-label" style="font-size:0.95rem;font-weight:600;margin-bottom:0.6rem;">Account Actions</div>', unsafe_allow_html=True)
            if u_name == "admin":
                st.info("ℹ The admin account is protected and cannot be deleted.")
            else:
                st.markdown(
                    '<div style="background:var(--surface);border:1px solid rgba(248,113,113,0.3);border-radius:var(--radius-md);padding:1.25rem;">'
                    '<div style="font-weight:600;color:var(--error);margin-bottom:0.4rem;">Danger Zone</div>'
                    '<p style="font-size:0.84rem;color:var(--text3);margin-bottom:0.85rem;">'
                    'Permanently delete your account and all associated query history. This action cannot be undone.'
                    '</p>',
                    unsafe_allow_html=True,
                )
                with st.form("form_delete_account", clear_on_submit=False):
                    del_pwd = st.text_input("Enter password to confirm deletion", type="password", key="del_acc_pwd")
                    confirm_del = st.checkbox("I understand that deleting my account is permanent", key="chk_confirm_del")
                    del_submitted = st.form_submit_button("Delete my account", use_container_width=True)

                if del_submitted:
                    if not del_pwd:
                        st.markdown('<div class="inline-error" style="margin-top:0.5rem;">✕ Please enter your password to confirm.</div>', unsafe_allow_html=True)
                    elif not confirm_del:
                        st.markdown('<div class="inline-error" style="margin-top:0.5rem;">✕ Please check the confirmation checkbox.</div>', unsafe_allow_html=True)
                    else:
                        try:
                            del_acc_resp = requests.delete(
                                f"{API_BASE_URL}/auth/account",
                                json={"password": del_pwd},
                                headers=_headers,
                                timeout=10,
                            )
                            if del_acc_resp.status_code == 200:
                                do_logout("Your account has been deleted successfully.")
                            else:
                                err_det = _parse_error_detail(del_acc_resp, "Account deletion failed.")
                                if del_acc_resp.status_code == 401 and ("expired" in err_det.lower() or "token" in err_det.lower()):
                                    do_logout("Session expired. Please sign in again.")
                                else:
                                    st.markdown(f'<div class="inline-error" style="margin-top:0.5rem;">✕ {err_det}</div>', unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"Could not connect to backend: {e}")

                st.markdown('</div>', unsafe_allow_html=True)
