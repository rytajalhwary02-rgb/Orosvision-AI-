import base64
import os
import time
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# -------------------------------------------------------------
# إعدادات الصفحة
# -------------------------------------------------------------
st.set_page_config(
    page_title="OrosVision AI",
    page_icon="logo.png" if os.path.exists("logo.png") else None,
    layout="wide"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.42
WEIGHTS_PATH = "best_glaucoma_clahe_finetuned.pth"
LOGO_PATH = "logo.png"

def get_logo_base64(logo_path: str) -> str | None:
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None

LOGO_B64 = get_logo_base64(LOGO_PATH)

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans Arabic', 'Plus Jakarta Sans', sans-serif !important;
        }

        h1, h2, h3, .med-title {
            font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif !important;
            color: #1e3a8a !important;
        }

        .logo-square-wrapper {
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 8px auto 16px auto;
        }

        .logo-square-box {
            display: flex;
            justify-content: center;
            align-items: center;
            background: #f8fafc;
            border: 1.5px solid #bfdbfe;
            border-radius: 22px;
            box-shadow: 0 10px 24px rgba(30, 58, 138, 0.08);
            overflow: hidden;
        }

        .logo-square-box img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            padding: 10px;
        }

        .med-blue-heading {
            text-align: center;
            color: #1d4ed8 !important;
            font-weight: 700 !important;
        }

        .med-blue-sub {
            text-align: center;
            color: #2563eb !important;
            font-weight: 500;
        }

        .med-card {
            background: rgba(248, 250, 252, 0.96);
            border: 1px solid #bfdbfe;
            border-radius: 20px;
            padding: 28px;
            box-shadow: 0 10px 28px rgba(30, 58, 138, 0.06);
        }

        .stButton > button {
            border-radius: 12px !important;
            border: 1px solid #93c5fd !important;
            color: #1e3a8a !important;
            font-weight: 600 !important;
            font-family: 'IBM Plex Sans Arabic', 'Plus Jakarta Sans', sans-serif !important;
        }

        .stButton > button:hover {
            border-color: #1d4ed8 !important;
            background-color: #eff6ff !important;
            color: #1d4ed8 !important;
        }
    </style>
""", unsafe_allow_html=True)

# =====================================================================
# [إضافة] طبقة التصميم: هوية داكنة سينمائية (مستوحاة من بوسترات الفيلم)
# كل القواعد هنا جديدة. لا تلمس أي سطر من كود التشخيص أو الموديل أو
# Grad-CAM أو نصوصك. الصفحات التشغيلية تبقى مقروءة على خلفية داكنة
# بأسطح أفتح قليلًا وحدود واضحة.
# =====================================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@200;300;400;500;600;700&family=Cormorant+Garamond:wght@400;500;600&display=swap');

:root{
    --ov-bg-0:#020710; --ov-bg-1:#041019;
    --ov-ink:#f2f7fa; --ov-ink-2:#b8c9d8; --ov-ink-3:#8397a8;
    --ov-line:rgba(188,214,238,.15); --ov-line-2:rgba(188,214,238,.07);
    --ov-warm:#ff7a3d; --ov-warm-2:#ffa878; --ov-cool:#a8dcec;
    --ov-teal:#4fb3e0; --ov-teal-2:#8fd4f2; --ov-mist:#eef4f8;
    --ov-font-ar:'IBM Plex Sans Arabic','Plus Jakarta Sans',sans-serif;
    --ov-font-en:'Plus Jakarta Sans','IBM Plex Sans Arabic',sans-serif;
}

html, body, .stApp{
    background-color: var(--ov-bg-0) !important;
    color: var(--ov-ink-2);
}

.stApp{
    background-image:
        radial-gradient(900px 520px at 84% -10%, rgba(79,179,224,.10), transparent 62%),
        radial-gradient(1000px 640px at 8% 2%, rgba(126,198,232,.07), transparent 66%),
        radial-gradient(1200px 900px at 52% 118%, rgba(16,86,132,.22), transparent 72%),
        linear-gradient(180deg,#041019 0%, #030912 45%, #020710 100%) !important;
    background-attachment: fixed !important;
    background-repeat: no-repeat !important;
}

.stApp::before{
    content:"";
    position:fixed; inset:0; pointer-events:none; z-index:0;
    background-image:
        radial-gradient(1.4px 1.4px at 12% 18%, rgba(255,255,255,.55), transparent 100%),
        radial-gradient(1.2px 1.2px at 27% 62%, rgba(255,255,255,.42), transparent 100%),
        radial-gradient(1.6px 1.6px at 41% 9%, rgba(255,255,255,.5), transparent 100%),
        radial-gradient(1.1px 1.1px at 58% 34%, rgba(255,255,255,.38), transparent 100%),
        radial-gradient(1.5px 1.5px at 71% 76%, rgba(255,255,255,.46), transparent 100%),
        radial-gradient(1.2px 1.2px at 88% 22%, rgba(255,255,255,.5), transparent 100%),
        radial-gradient(1.3px 1.3px at 94% 58%, rgba(255,255,255,.4), transparent 100%),
        radial-gradient(1.1px 1.1px at 6% 84%, rgba(255,255,255,.36), transparent 100%),
        radial-gradient(1.4px 1.4px at 35% 91%, rgba(255,255,255,.4), transparent 100%),
        radial-gradient(1.2px 1.2px at 64% 96%, rgba(255,255,255,.34), transparent 100%),
        radial-gradient(1.1px 1.1px at 49% 51%, rgba(255,255,255,.3), transparent 100%),
        radial-gradient(1.3px 1.3px at 78% 44%, rgba(255,255,255,.3), transparent 100%),
        url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'><filter id='g'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/><feColorMatrix type='saturate' values='0'/></filter><rect width='180' height='180' filter='url(%23g)' opacity='0.6'/></svg>");
    background-size: auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, 180px 180px;
    background-repeat: repeat;
    opacity:.07;
}

[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"], #MainMenu, footer{ visibility:hidden; height:0; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5{
    color:#f2f8fc !important;
    font-family: var(--ov-font-en) !important;
    font-weight: 400 !important;
    letter-spacing: -.01em;
}

:where([data-testid="stMarkdownContainer"]) p,
:where([data-testid="stMarkdownContainer"]) li,
:where([data-testid="stMarkdownContainer"]) span,
:where([data-testid="stWidgetLabel"]) p,
:where([data-testid="stCaptionContainer"]){
    color: var(--ov-ink-2) !important;
}
:where([data-testid="stMarkdownContainer"]) strong{ color:#f4f9fd !important; font-weight:600 !important; }
:where([data-testid="stMarkdownContainer"]) code{
    background:#0a1119 !important; border:1px solid var(--ov-line) !important;
    color:#cfe3f0 !important; border-radius:2px !important;
}

hr{ border:none !important; border-top:1px solid var(--ov-line) !important; margin:26px 0 !important; }

/* ---------- buttons: hairline ghost, warm on intent ---------- */
.stButton > button, [data-testid="stFormSubmitButton"] button{
    font-family: var(--ov-font-ar) !important;
}
.stButton > button{
    background: rgba(255,255,255,.015) !important;
    border: 1px solid rgba(198,220,238,.20) !important;
    color: #dbe8f2 !important;
    border-radius: 3px !important;
    font-weight: 500 !important;
    min-height: 42px !important;
    transition: border-color .18s ease, background .18s ease, color .18s ease, box-shadow .18s ease !important;
}
.stButton > button:hover{
    border-color: rgba(79,179,224,.6) !important;
    background: rgba(79,179,224,.07) !important;
    color: #ffffff !important;
    box-shadow: 0 0 0 1px rgba(79,179,224,.12), 0 10px 26px rgba(0,0,0,.45) !important;
}
.stButton > button:focus:not(:active){ border-color: rgba(79,179,224,.7) !important; }
[data-testid="stFormSubmitButton"] button{
    background: linear-gradient(100deg,#4fb3e0,#8fd4f2) !important;
    border: none !important; color: #04222a !important;
    font-weight: 700 !important; border-radius: 3px !important;
    box-shadow: 0 12px 34px rgba(79,179,224,.20) !important;
}

.stButton > button p, .stButton > button span, .stButton > button div,
[data-testid="stFormSubmitButton"] button p, [data-testid="stFormSubmitButton"] button span, [data-testid="stFormSubmitButton"] button div{
    color: inherit !important;
}

/* ---------- clinical surfaces: lifted, high contrast ---------- */
[data-testid="stForm"]{
    background: linear-gradient(172deg, rgba(14,22,34,.96), rgba(9,15,24,.97)) !important;
    border: 1px solid rgba(198,220,238,.16) !important;
    border-radius: 5px !important;
    padding: 24px !important;
    box-shadow: 0 28px 70px rgba(0,0,0,.5) !important;
}
.stTextInput input, .stNumberInput input, .stTextArea textarea, .stDateInput input{
    background: #0b131e !important; color: #f2f8fc !important;
    border: 1px solid rgba(198,220,238,.18) !important; border-radius: 3px !important;
}
.stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus{
    border-color: rgba(79,179,224,.62) !important; box-shadow: 0 0 0 1px rgba(79,179,224,.16) !important;
}
div[data-baseweb="select"] > div{
    background: #0b131e !important; border: 1px solid rgba(198,220,238,.18) !important;
    color: #f2f8fc !important; border-radius: 3px !important;
}
div[data-baseweb="popover"] li, div[data-baseweb="menu"]{ background:#0b131e !important; color:#e9f2f9 !important; }
.stTextInput label, .stNumberInput label, .stSelectbox label, .stTextArea label,
.stCheckbox label, .stFileUploader label, .stRadio label, [data-testid="stWidgetLabel"] label{
    color: #b3c5d4 !important;
}
.stCheckbox [data-testid="stCheckbox"] span, .stCheckbox p{ color:#c7d6e2 !important; }
[data-testid="stFileUploaderDropzone"]{
    background: rgba(255,255,255,.02) !important;
    border: 1px dashed rgba(198,220,238,.26) !important;
    border-radius: 4px !important;
}
[data-testid="stFileUploaderDropzone"] *{ color:#a9bccc !important; }
[data-testid="stFileUploaderDropzone"] button{
    background: rgba(255,255,255,.04) !important; color:#e9f2f9 !important;
    border: 1px solid rgba(198,220,238,.24) !important; border-radius:3px !important;
}
/* streamlit 1.65 react-aria widgets */
[data-testid="stSelectbox"] [role="group"]{
    background:#0b131e !important; border:1px solid rgba(198,220,238,.18) !important; border-radius:3px !important;
}
[data-testid="stSelectbox"] input{ background:transparent !important; color:#f2f8fc !important; }
[data-testid="stSelectbox"] button{ background:transparent !important; color:#9db1c1 !important; }
[data-testid="stSelectbox"] svg{ fill:#9db1c1 !important; color:#9db1c1 !important; }
[role="listbox"]{ background:#0b131e !important; border:1px solid rgba(198,220,238,.2) !important; border-radius:3px !important; }
[role="option"]{ color:#e9f2f9 !important; background:transparent !important; }
[role="option"]:hover, [role="option"][data-focused="true"]{ background:rgba(79,179,224,.14) !important; color:#fff !important; }
[data-testid="stNumberInputContainer"]{
    background:#0b131e !important; border:1px solid rgba(198,220,238,.18) !important; border-radius:3px !important;
}
[data-testid="stNumberInputField"]{ background:transparent !important; color:#f2f8fc !important; }
[data-testid="stNumberInputContainer"] button{ background:transparent !important; border-left:1px solid rgba(198,220,238,.14) !important; }
[data-testid="stNumberInputContainer"] button svg{ fill:#9db1c1 !important; }
[data-testid="stCheckbox"] label > div:nth-of-type(1){ border-radius:2px !important; }
[data-testid="stCheckbox"] label:has(input:not(:checked)) > div:nth-of-type(1){
    background:transparent !important; border:1px solid rgba(198,220,238,.42) !important;
}
[data-testid="stCheckbox"] label:has(input:checked) > div:nth-of-type(1){
    background:#4fb3e0 !important; border:1px solid #4fb3e0 !important;
}
[data-testid="stCheckbox"] label:has(input:checked) > div:nth-of-type(1) svg{ fill:#04222a !important; }
[data-testid="stExpander"]{
    border:1px solid rgba(198,220,238,.13) !important;
    border-radius:3px !important;
    background: rgba(255,255,255,.015) !important;
    margin-bottom:10px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{ color:#e8f1f9 !important; }
[data-testid="stExpander"] summary:hover{ background: rgba(79,179,224,.06) !important; }
[data-testid="stExpander"] summary svg{ fill:#9db1c1 !important; color:#9db1c1 !important; }
[data-testid="stExpander"] p, [data-testid="stExpander"] li{ color:#a9bccb !important; }
[data-testid="stMetric"]{
    background: linear-gradient(172deg, rgba(15,24,37,.96), rgba(9,15,24,.97)) !important;
    border: 1px solid rgba(198,220,238,.16) !important;
    border-radius: 4px !important;
    padding: 18px 20px !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div{
    color: #ffffff !important; font-family: var(--ov-font-en) !important; font-weight: 300 !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p{ color:#93a7ba !important; }
[data-testid="stMetricDelta"]{ color:#8fd8c4 !important; }
[data-testid="stAlert"]{
    background: rgba(20,30,44,.92) !important;
    border: 1px solid rgba(198,220,238,.16) !important;
    border-radius: 4px !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] span, [data-testid="stAlert"] div{ color:#e6eff7 !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]){ background: rgba(58,16,22,.62) !important; border-color: rgba(255,120,110,.34) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]){ background: rgba(12,44,38,.55) !important; border-color: rgba(110,220,180,.30) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]){ background: rgba(52,36,10,.55) !important; border-color: rgba(255,186,90,.32) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]){ background: rgba(12,32,52,.6) !important; border-color: rgba(120,190,232,.30) !important; }
[data-testid="stSpinner"] *, [data-testid="stSpinner"] p{ color:#b3c5d4 !important; }
[data-testid="stImage"] img{ border-radius:3px; border:1px solid var(--ov-line); }

/* ================= content pages ================= */
.ov-wrap{
    direction: rtl; text-align: right;
    font-family: var(--ov-font-ar);
    color: var(--ov-ink-2);
    max-width: 1080px; margin: 0 auto; padding-top: 6px;
}

/* ---------- hero: the poster moment ---------- */
.ov-hero{
    position: relative; overflow: hidden;
    border: 1px solid rgba(198,220,238,.16);
    border-radius: 5px;
    padding: 56px 44px 44px 44px;
    margin: 10px 0 30px 0;
    background:
        radial-gradient(62% 96% at 88% -6%, rgba(79,179,224,.17), transparent 62%),
        radial-gradient(74% 120% at 26% -20%, rgba(160,208,240,.12), transparent 64%),
        linear-gradient(158deg, #061620 0%, #041019 52%, #020a10 100%);
    box-shadow: 0 40px 90px rgba(0,0,0,.6), inset 0 1px 0 rgba(210,235,255,.06);
}
.ov-hero::after{
    content:""; position:absolute; top:0; right:0; left:0; height:1px;
    background: linear-gradient(90deg, transparent 4%, rgba(79,179,224,.7) 28%, rgba(238,244,248,.3) 62%, transparent 96%);
}
.ov-hero-art{ position:absolute; inset:0; pointer-events:none; overflow:hidden; border-radius:inherit; }
.ov-iris{
    position:absolute; left:-170px; top:-160px; width:700px; height:700px; border-radius:50%;
    background-image: var(--ov-lens);
    background-size: 100% 100%; background-repeat: no-repeat; background-position: center;
    opacity:.62; filter: saturate(1.05);
}
.ov-plume{
    position:absolute; right:-140px; top:-170px; width:560px; height:460px; transform: rotate(-16deg);
    background: radial-gradient(58% 52% at 42% 58%, rgba(255,255,255,.17), rgba(210,236,255,.06) 46%, transparent 72%);
    filter: blur(30px); opacity:.9;
}
.ov-mark{ position:absolute; width:30px; height:30px; opacity:.5; }
.ov-mark-a{ left:20px; bottom:18px; border-left:1px solid rgba(198,220,238,.35); border-bottom:1px solid rgba(198,220,238,.35); }
.ov-mark-b{ right:20px; top:18px; border-right:1px solid rgba(198,220,238,.35); border-top:1px solid rgba(198,220,238,.35); }
.ov-mark-c{ right:24px; bottom:22px; width:7px; height:7px; border:1px solid rgba(255,122,61,.75); background:rgba(255,122,61,.25); }
.ov-tagline{
    position:absolute; left:24px; top:22px; font-family:var(--ov-font-en);
    font-size:9.5px; letter-spacing:.34em; text-transform:uppercase; color:rgba(198,220,238,.42);
}

.ov-eyebrow{
    position:relative; display:inline-block;
    font-family: var(--ov-font-en);
    font-size: 10.5px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase;
    color: #cfe0ec;
    background: rgba(255,255,255,.02);
    border: 1px solid rgba(198,220,238,.20);
    border-radius: 2px; padding: 7px 13px; margin-bottom: 26px;
}
.ov-h1{
    position:relative;
    font-family: var(--ov-font-ar);
    font-size: 54px; line-height: 1.18; font-weight: 300;
    color: #ffffff !important;
    letter-spacing: 0;
    margin: 0 0 18px 0;
    text-shadow: 0 0 44px rgba(180,220,245,.22);
}
.ov-lead{
    position:relative;
    font-size: 17px; line-height: 2.05; color: #b9cad8 !important;
    max-width: 800px; margin: 0; font-weight: 300;
}
.ov-hero-note{
    position:relative;
    font-size: 12.5px; line-height: 1.9; color: #8497a8 !important;
    margin: 24px 0 0 0; padding-top: 16px;
    border-top: 1px solid rgba(198,220,238,.12);
    max-width: 760px;
}

/* ---------- stats: hairline ledger, not cards ---------- */
.ov-stats{
    display:grid; grid-template-columns: repeat(4,1fr); gap:0;
    border-top:1px solid rgba(198,220,238,.16);
    border-bottom:1px solid rgba(198,220,238,.16);
    margin: 0 0 12px 0;
}
.ov-stat{ padding: 24px 20px; border-left:1px solid rgba(198,220,238,.09); }
.ov-stat:first-child{ border-left:none; }
.ov-stat b{
    display:block; font-family: var(--ov-font-en);
    font-size: 31px; font-weight: 200; color:#ffffff !important;
    line-height: 1.15; text-align: right; letter-spacing: -.01em;
}
.ov-stat span{ display:block; font-size:12.5px; line-height:1.75; color:#8fa3b5 !important; margin-top:10px; font-weight:300; }
.ov-stat i{
    display:block; font-style:normal; font-family: var(--ov-font-en);
    font-size: 9.5px; letter-spacing:.1em; text-transform:uppercase;
    color:#5d7183 !important; margin-top:14px; padding-top:10px;
    border-top:1px solid rgba(198,220,238,.08);
}

/* ---------- sections ---------- */
.ov-sec{ margin: 54px 0 0 0; }
.ov-kicker{
    display:inline-flex; align-items:center; gap:12px;
    font-family: var(--ov-font-ar);
    font-size: 12px; font-weight: 600; letter-spacing:0;
    color: #5fbdea !important; margin-bottom: 12px;
}
.ov-kicker::after{
    content:""; width:64px; height:1px;
    background: repeating-linear-gradient(90deg, rgba(140,210,246,.5) 0 1px, transparent 1px 4px);
}
.ov-h2{
    font-family: var(--ov-font-ar);
    font-size: 31px; font-weight: 300; color:#f4f9fd !important;
    line-height: 1.45; margin: 0 0 18px 0; letter-spacing:0;
}
.ov-h3{ font-size: 19px; font-weight: 500; color:#eaf3fa !important; line-height:1.6; margin:0 0 10px 0; }
.ov-p{ font-size: 16px; line-height: 2.05; color:#a9bccb !important; margin: 0 0 16px 0; font-weight:300; }
.ov-p:last-child{ margin-bottom:0; }
.ov-muted{ font-size: 13px; line-height:1.85; color:#7d91a4 !important; }

.ov-grid-2{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.ov-grid-3{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }

.ov-card{
    position:relative;
    background: linear-gradient(168deg, rgba(13,21,32,.9), rgba(7,12,19,.92));
    border: 1px solid rgba(198,220,238,.13);
    border-radius: 3px; padding: 26px 24px;
    transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
}
.ov-card:hover{
    border-color: rgba(198,220,238,.28);
    transform: translateY(-2px);
    box-shadow: 0 22px 50px rgba(0,0,0,.45);
}
.ov-card h4{
    font-family: var(--ov-font-ar);
    font-size: 16.5px; font-weight: 500; color:#f1f8fd !important;
    margin: 0 0 10px 0; line-height:1.6;
}
.ov-card p{ font-size: 14px; line-height:1.95; color:#9db1c1 !important; margin:0; font-weight:300; }
.ov-card .ov-idx{
    display:inline-block; font-family: var(--ov-font-en);
    font-size: 9.5px; font-weight:500; letter-spacing:.22em;
    color: #ff8a52 !important; background: transparent;
    border: 1px solid rgba(255,122,61,.34);
    border-radius: 2px; padding: 3px 8px; margin-bottom: 14px;
}

.ov-steps{ display:grid; grid-template-columns:1fr; gap:0; margin-top:6px; }
.ov-step{
    display:grid; grid-template-columns: 52px 1fr; gap:18px; align-items:start;
    background: transparent; border:none; border-top:1px solid rgba(198,220,238,.10);
    border-radius:0; padding: 20px 0;
}
.ov-step:last-child{ border-bottom:1px solid rgba(198,220,238,.10); }
.ov-step-n{
    width: 38px; height: 38px; border-radius: 50%;
    background: transparent; border: 1px solid rgba(198,220,238,.28);
    color:#dbe9f4 !important; font-family: var(--ov-font-en);
    font-size: 14px; font-weight: 300;
    display:flex; align-items:center; justify-content:center;
}
.ov-step h4{ font-size:16px; font-weight:500; color:#f1f8fd !important; margin: 6px 0 8px 0; }
.ov-step p{ font-size:14px; line-height:1.95; color:#9db1c1 !important; margin:0; font-weight:300; }

.ov-step code, .ov-code{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; background:#0a1119 !important;
    border:1px solid rgba(198,220,238,.16) !important; border-radius:2px;
    padding: 1px 6px; color:#cfe3f0 !important; direction:ltr; display:inline-block;
}

.ov-rows{
    border-top:1px solid rgba(198,220,238,.16);
    border-bottom:1px solid rgba(198,220,238,.16);
    border-radius:0; overflow:hidden; background: transparent;
}
.ov-row{
    display:grid; grid-template-columns: 220px 1fr; gap:20px;
    padding: 16px 2px; border-bottom:1px solid rgba(198,220,238,.08);
}
.ov-row:last-child{ border-bottom:none; }
.ov-row-l{ font-size:14px; font-weight:500; color:#e8f1f9 !important; line-height:1.8; }
.ov-row-r{ font-size:14px; line-height:1.9; color:#9db1c1 !important; font-weight:300; }

.ov-quote{
    border-right: 2px solid var(--ov-teal);
    background: linear-gradient(270deg, rgba(79,179,224,.08), rgba(79,179,224,0) 68%);
    border-radius: 0; padding: 26px 26px 22px 22px; margin:0;
}
.ov-quote p{
    font-size: 20px; line-height:1.85; font-weight: 300; color:#ffffff !important;
    margin: 0 0 12px 0;
}
.ov-quote span{ font-size:12px; color:#8497a8 !important; }

.ov-note{
    background: rgba(255,255,255,.02);
    border: 1px dashed rgba(198,220,238,.18);
    border-radius: 3px; padding: 16px 18px;
    font-size:13px; line-height:1.9; color:#9db1c1 !important; margin-top:16px;
}
.ov-alert{
    background: rgba(58,16,22,.5);
    border: 1px solid rgba(255,120,110,.26);
    border-right: 3px solid #ff6b5f;
    border-radius: 3px; padding: 18px 20px; margin-top:16px;
}
.ov-alert b{ display:block; color:#ffb3ab !important; font-size:14.5px; margin-bottom:8px; }
.ov-alert p{ font-size:13.5px; line-height:1.9; color:#f0d0cd !important; margin:0; }

.ov-tags{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
.ov-tag{
    font-family: var(--ov-font-en);
    font-size: 10px; font-weight:500; letter-spacing:.12em; text-transform:uppercase;
    color:#b9cad8 !important; background: transparent;
    border:1px solid rgba(198,220,238,.20); border-radius:2px; padding:5px 10px;
}

.ov-bullets{ margin:0; padding:0 0 0 0; list-style:none; }
.ov-bullets li{
    position:relative; font-size:14.5px; line-height:2.0; color:#a9bccb !important;
    margin-bottom:10px; padding-right:20px; font-weight:300;
}
.ov-bullets li::before{
    content:""; position:absolute; right:0; top:12px;
    width:5px; height:5px; border-radius:0; background: var(--ov-warm);
}

.ov-refs{ font-size:12.5px; line-height:1.95; color:#7d91a4 !important; direction:ltr; text-align:left; }
.ov-refs li{ margin-bottom:10px; }

/* ---------- footer ---------- */
.ov-foot{
    direction: rtl; text-align: right;
    font-family: var(--ov-font-ar);
    max-width: 1080px; margin: 64px auto 14px auto; padding-top: 22px;
    border-top: 1px solid rgba(198,220,238,.14);
}
.ov-foot-top{ display:flex; flex-wrap:wrap; gap:12px; align-items:baseline; justify-content:space-between; }
.ov-foot-brand{
    font-family: var(--ov-font-en); font-size:13px; font-weight:500;
    letter-spacing:.16em; text-transform:uppercase; color:#e9f2f9 !important;
}
.ov-foot-brand span{
    font-family: var(--ov-font-ar); font-weight:300; font-size:13px;
    letter-spacing:0; text-transform:none; color:#8fa3b5 !important; margin-right:12px;
}
.ov-foot-note{ font-size:12px; line-height:1.9; color:#6f8296 !important; margin-top:12px; font-weight:300; }
.ov-foot-legal{
    font-family: var(--ov-font-en);
    font-size:9.5px; letter-spacing:.24em; text-transform:uppercase;
    color:#4e6072 !important; margin-top:14px; direction:ltr; text-align:right;
}

/* ---------- her clinical blocks, re-lit for dark ---------- */
.med-card{
    background: linear-gradient(172deg, rgba(14,22,34,.96), rgba(9,15,24,.97)) !important;
    border: 1px solid rgba(198,220,238,.16) !important;
    border-radius: 5px !important;
    box-shadow: 0 28px 70px rgba(0,0,0,.5) !important;
    color: #e6eff7 !important;
}
.med-card h2{ color:#f2f8fc !important; }
.med-card p[style*="19px"]{ color:#b3dff6 !important; }
.med-card p[style*="17px"]{ color:#c3d4e1 !important; }
.med-card div[style*="rgba(239, 246, 255"]{
    background: linear-gradient(120deg, rgba(79,179,224,.10), rgba(238,244,248,.05)) !important;
    border-right: 3px solid var(--ov-teal) !important;
    border-radius: 3px !important;
}
.med-card div[style*="rgba(239, 246, 255"] p{ color:#d2ecfa !important; }
.logo-square-box{
    background: linear-gradient(180deg,#f4f8fc 0%, #dfe8f1 100%) !important;
    border: 1px solid rgba(210,235,255,.28) !important;
    border-radius: 4px !important;
    box-shadow: 0 34px 80px rgba(0,0,0,.6), 0 0 0 1px rgba(0,0,0,.4), 0 0 90px rgba(150,205,240,.14) !important;
}
.med-blue-heading{ color:#f2f8fc !important; font-weight:300 !important; letter-spacing:0 !important; }
h1.med-blue-heading{
    font-size: 44px !important; letter-spacing: .01em !important;
    text-shadow: 0 0 60px rgba(180,220,245,.25);
}
.med-blue-sub{ color:#93a7ba !important; font-weight:300 !important; }

/* ---------- nav: hairline row, warm underline for active ---------- */
[class*="st-key-ov_nav_"] button{
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid rgba(198,220,238,.14) !important;
    border-radius: 0 !important;
    color: #9db1c1 !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    min-height: 40px !important;
    letter-spacing: 0 !important;
}
[class*="st-key-ov_nav_"] button:hover{
    color: #ffffff !important; background: transparent !important;
    border-bottom-color: rgba(79,179,224,.6) !important; box-shadow:none !important;
}

@media (max-width: 900px){
    [class*="st-key-ov_nav_"] button{ min-height:34px !important; padding:2px 4px !important; font-size:11.5px !important; }
    .ov-stats{ grid-template-columns: 1fr 1fr; }
    .ov-stat:nth-child(2){ border-left:none; }
    .ov-grid-2, .ov-grid-3{ grid-template-columns: 1fr; }
    .ov-row{ grid-template-columns: 1fr; gap:6px; }
    .ov-h1{ font-size: 33px; }
    h1.med-blue-heading{ font-size: 30px !important; }
    .ov-hero{ padding: 34px 22px 30px 22px; }
    .ov-h2{ font-size: 23px; }
    .ov-iris{ left:-160px; top:-120px; }
    .ov-tagline{ display:none; }
}

/* ---------- splash: the poster ---------- */
.stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
    background-image:
        radial-gradient(560px 380px at 50% 2%, rgba(79,179,224,.16), rgba(79,179,224,0) 72%),
        radial-gradient(900px 900px at 50% 34%, rgba(238,244,248,.07), rgba(238,244,248,0) 70%),
        radial-gradient(1200px 800px at 50% 108%, rgba(16,86,132,.22), rgba(16,86,132,0) 74%);
    background-repeat: no-repeat;
    background-position: center top, center top, center top;
}
h1.med-blue-heading{
    letter-spacing: .12em !important;
    font-weight: 200 !important;
    color: #ffffff !important;
    text-shadow: 0 0 80px rgba(180,220,245,.28);
}
h3.med-blue-heading{
    font-weight: 200 !important; color: #cfe3f2 !important;
    text-shadow: 0 0 50px rgba(150,205,240,.25);
}
.stApp:has(h1.med-blue-heading) [data-testid="stButton"] button{
    background: linear-gradient(100deg,#f6faf9,#dceceb) !important;
    border: none !important; color: #04222a !important;
    font-weight: 600 !important; letter-spacing: 0 !important;
    box-shadow: 0 18px 46px rgba(79,179,224,.20) !important;
}
.stApp:has(h1.med-blue-heading) [data-testid="stButton"] button:hover{
    box-shadow: 0 22px 60px rgba(79,179,224,.30) !important;
    filter: brightness(1.03);
}
.stApp:has(h1.med-blue-heading) [class*="st-key-ov_splash_about"] button{
    background: transparent !important;
    border: 1px solid rgba(198,220,238,.26) !important;
    color: #dbe8f2 !important;
    box-shadow: none !important;
}
.stApp:has(h1.med-blue-heading) [class*="st-key-ov_splash_about"] button:hover{
    border-color: rgba(79,179,224,.6) !important; color:#fff !important;
    background: rgba(79,179,224,.07) !important;
}
[class*="st-key-ov_home_cta_intake"] button{
    background: linear-gradient(100deg,#f6faf9,#dceceb) !important;
    border: none !important; color: #04222a !important; font-weight: 600 !important;
    box-shadow: 0 16px 40px rgba(79,179,224,.18) !important;
}
[class*="st-key-ov_home_cta_intake"] button:hover{ filter: brightness(1.03); box-shadow: 0 20px 54px rgba(79,179,224,.28) !important; }
/* ================= lens motif: engraved contour lines ================= */
:root{ --ov-lens: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA4MDAgODAwIj48ZGVmcz48cmFkaWFsR3JhZGllbnQgaWQ9ImMiIGN4PSI1MCUiIGN5PSI1MCUiIHI9IjUwJSI+PHN0b3Agb2Zmc2V0PSIwIiBzdG9wLWNvbG9yPSIjZmZmIiBzdG9wLW9wYWNpdHk9Ii41Ii8+PHN0b3Agb2Zmc2V0PSIuMzgiIHN0b3AtY29sb3I9IiNkZmY4ZmEiIHN0b3Atb3BhY2l0eT0iLjE3Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjYmZlZWYyIiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjwvZGVmcz48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNkOWY0ZjciIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQwMCw0MDApIj48Y2lyY2xlIHI9IjE0IiBzdHJva2Utb3BhY2l0eT0iMC4zNCIgc3Ryb2tlLXdpZHRoPSIxLjMiLz48Y2lyY2xlIHI9IjIyIiBzdHJva2Utb3BhY2l0eT0iMC4zMyIgc3Ryb2tlLXdpZHRoPSIxLjMiLz48Y2lyY2xlIHI9IjI5IiBzdHJva2Utb3BhY2l0eT0iMC4zMiIgc3Ryb2tlLXdpZHRoPSIxLjMiLz48Y2lyY2xlIHI9IjM3IiBzdHJva2Utb3BhY2l0eT0iMC4zMiIgc3Ryb2tlLXdpZHRoPSIxLjMiIHN0cm9rZS1kYXNoYXJyYXk9IjEuNSA3Ii8+PGNpcmNsZSByPSI0NCIgc3Ryb2tlLW9wYWNpdHk9IjAuMzEiIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI1MiIgc3Ryb2tlLW9wYWNpdHk9IjAuMzAiIHN0cm9rZS13aWR0aD0iMS4yIiBzdHJva2UtZGFzaGFycmF5PSI2IDEwIi8+PGNpcmNsZSByPSI2MCIgc3Ryb2tlLW9wYWNpdHk9IjAuMjkiIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI2NyIgc3Ryb2tlLW9wYWNpdHk9IjAuMjgiIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI3NSIgc3Ryb2tlLW9wYWNpdHk9IjAuMjgiIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI4MiIgc3Ryb2tlLW9wYWNpdHk9IjAuMjciIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI5MCIgc3Ryb2tlLW9wYWNpdHk9IjAuMjYiIHN0cm9rZS13aWR0aD0iMS4yIi8+PGNpcmNsZSByPSI5OCIgc3Ryb2tlLW9wYWNpdHk9IjAuMjUiIHN0cm9rZS13aWR0aD0iMS4xIi8+PGNpcmNsZSByPSIxMDUiIHN0cm9rZS1vcGFjaXR5PSIwLjI1IiBzdHJva2Utd2lkdGg9IjEuMSIgc3Ryb2tlLWRhc2hhcnJheT0iMS41IDciLz48Y2lyY2xlIHI9IjExMyIgc3Ryb2tlLW9wYWNpdHk9IjAuMjQiIHN0cm9rZS13aWR0aD0iMS4xIi8+PGNpcmNsZSByPSIxMjAiIHN0cm9rZS1vcGFjaXR5PSIwLjIzIiBzdHJva2Utd2lkdGg9IjEuMSIvPjxjaXJjbGUgcj0iMTI4IiBzdHJva2Utb3BhY2l0eT0iMC4yMiIgc3Ryb2tlLXdpZHRoPSIxLjEiLz48Y2lyY2xlIHI9IjEzNiIgc3Ryb2tlLW9wYWNpdHk9IjAuMjIiIHN0cm9rZS13aWR0aD0iMS4xIi8+PGNpcmNsZSByPSIxNDMiIHN0cm9rZS1vcGFjaXR5PSIwLjIxIiBzdHJva2Utd2lkdGg9IjEuMSIvPjxjaXJjbGUgcj0iMTUxIiBzdHJva2Utb3BhY2l0eT0iMC4yMCIgc3Ryb2tlLXdpZHRoPSIxLjAiIHN0cm9rZS1kYXNoYXJyYXk9IjYgMTAiLz48Y2lyY2xlIHI9IjE1OCIgc3Ryb2tlLW9wYWNpdHk9IjAuMjAiIHN0cm9rZS13aWR0aD0iMS4wIi8+PGNpcmNsZSByPSIxNjYiIHN0cm9rZS1vcGFjaXR5PSIwLjE5IiBzdHJva2Utd2lkdGg9IjEuMCIvPjxjaXJjbGUgcj0iMTc0IiBzdHJva2Utb3BhY2l0eT0iMC4xOCIgc3Ryb2tlLXdpZHRoPSIxLjAiIHN0cm9rZS1kYXNoYXJyYXk9IjEuNSA3Ii8+PGNpcmNsZSByPSIxODEiIHN0cm9rZS1vcGFjaXR5PSIwLjE4IiBzdHJva2Utd2lkdGg9IjEuMCIvPjxjaXJjbGUgcj0iMTg5IiBzdHJva2Utb3BhY2l0eT0iMC4xNyIgc3Ryb2tlLXdpZHRoPSIxLjAiLz48Y2lyY2xlIHI9IjE5NiIgc3Ryb2tlLW9wYWNpdHk9IjAuMTYiIHN0cm9rZS13aWR0aD0iMS4wIi8+PGNpcmNsZSByPSIyMDQiIHN0cm9rZS1vcGFjaXR5PSIwLjE2IiBzdHJva2Utd2lkdGg9IjAuOSIvPjxjaXJjbGUgcj0iMjEyIiBzdHJva2Utb3BhY2l0eT0iMC4xNSIgc3Ryb2tlLXdpZHRoPSIwLjkiLz48Y2lyY2xlIHI9IjIyMiIgc3Ryb2tlLW9wYWNpdHk9IjAuMTQiIHN0cm9rZS13aWR0aD0iMC45Ii8+PGNpcmNsZSByPSIyMzIiIHN0cm9rZS1vcGFjaXR5PSIwLjEzIiBzdHJva2Utd2lkdGg9IjAuOSIvPjxjaXJjbGUgcj0iMjQzIiBzdHJva2Utb3BhY2l0eT0iMC4xMiIgc3Ryb2tlLXdpZHRoPSIwLjkiLz48Y2lyY2xlIHI9IjI1MyIgc3Ryb2tlLW9wYWNpdHk9IjAuMTIiIHN0cm9rZS13aWR0aD0iMC45IiBzdHJva2UtZGFzaGFycmF5PSIxLjUgNyIvPjxjaXJjbGUgcj0iMjY0IiBzdHJva2Utb3BhY2l0eT0iMC4xMSIgc3Ryb2tlLXdpZHRoPSIwLjgiIHN0cm9rZS1kYXNoYXJyYXk9IjYgMTAiLz48Y2lyY2xlIHI9IjI3NCIgc3Ryb2tlLW9wYWNpdHk9IjAuMTAiIHN0cm9rZS13aWR0aD0iMC44Ii8+PGNpcmNsZSByPSIyODQiIHN0cm9rZS1vcGFjaXR5PSIwLjA5IiBzdHJva2Utd2lkdGg9IjAuOCIvPjxjaXJjbGUgcj0iMjk1IiBzdHJva2Utb3BhY2l0eT0iMC4wOSIgc3Ryb2tlLXdpZHRoPSIwLjgiLz48Y2lyY2xlIHI9IjMwNSIgc3Ryb2tlLW9wYWNpdHk9IjAuMDgiIHN0cm9rZS13aWR0aD0iMC44Ii8+PGNpcmNsZSByPSIzMTYiIHN0cm9rZS1vcGFjaXR5PSIwLjA3IiBzdHJva2Utd2lkdGg9IjAuNyIvPjxjaXJjbGUgcj0iMzI2IiBzdHJva2Utb3BhY2l0eT0iMC4wNyIgc3Ryb2tlLXdpZHRoPSIwLjciLz48Y2lyY2xlIHI9IjMzNiIgc3Ryb2tlLW9wYWNpdHk9IjAuMDYiIHN0cm9rZS13aWR0aD0iMC43Ii8+PGNpcmNsZSByPSIzNDciIHN0cm9rZS1vcGFjaXR5PSIwLjA2IiBzdHJva2Utd2lkdGg9IjAuNyIgc3Ryb2tlLWRhc2hhcnJheT0iMS41IDciLz48Y2lyY2xlIHI9IjM1NyIgc3Ryb2tlLW9wYWNpdHk9IjAuMDUiIHN0cm9rZS13aWR0aD0iMC43Ii8+PGNpcmNsZSByPSIzNjgiIHN0cm9rZS1vcGFjaXR5PSIwLjA1IiBzdHJva2Utd2lkdGg9IjAuNiIvPjxjaXJjbGUgcj0iMzc4IiBzdHJva2Utb3BhY2l0eT0iMC4wNCIgc3Ryb2tlLXdpZHRoPSIwLjYiLz48Y2lyY2xlIHI9IjM4OCIgc3Ryb2tlLW9wYWNpdHk9IjAuMDQiIHN0cm9rZS13aWR0aD0iMC42Ii8+PC9nPjxnIGZpbGw9IiNlYWZjZmYiIGZpbGwtb3BhY2l0eT0iLjIyIj48Y2lyY2xlIGN4PSI0NTUiIGN5PSI0NzkiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ0NiIgY3k9IjQ4NSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDM1IiBjeT0iNDg5IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0MjUiIGN5PSI0OTMiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQxNCIgY3k9IjQ5NSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDAzIiBjeT0iNDk2IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzOTIiIGN5PSI0OTYiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM4MSIgY3k9IjQ5NCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzcwIiBjeT0iNDkxIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNTkiIGN5PSI0ODciIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM1MCIgY3k9IjQ4MiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzQwIiBjeT0iNDc1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMzIiIGN5PSI0NjgiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMyNSIgY3k9IjQ2MCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzE4IiBjeT0iNDUwIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMTMiIGN5PSI0NDEiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMwOSIgY3k9IjQzMCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzA2IiBjeT0iNDE5IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMDQiIGN5PSI0MDgiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMwNCIgY3k9IjM5NyIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzA1IiBjeT0iMzg2IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMDciIGN5PSIzNzUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMxMSIgY3k9IjM2NSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzE2IiBjeT0iMzU0IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMjEiIGN5PSIzNDUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMyOCIgY3k9IjMzNiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzM2IiBjeT0iMzI4IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNDUiIGN5PSIzMjEiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM1NCIgY3k9IjMxNSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzY1IiBjeT0iMzExIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNzUiIGN5PSIzMDciIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM4NiIgY3k9IjMwNSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzk3IiBjeT0iMzA0IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0MDgiIGN5PSIzMDQiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQxOSIgY3k9IjMwNiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDMwIiBjeT0iMzA5IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NDEiIGN5PSIzMTMiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ1MCIgY3k9IjMxOCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDYwIiBjeT0iMzI1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NjgiIGN5PSIzMzIiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ3NSIgY3k9IjM0MCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDgyIiBjeT0iMzUwIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0ODciIGN5PSIzNTkiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ5MSIgY3k9IjM3MCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDk0IiBjeT0iMzgxIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0OTYiIGN5PSIzOTIiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ5NiIgY3k9IjQwMyIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDk1IiBjeT0iNDE0IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0OTMiIGN5PSI0MjUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ4OSIgY3k9IjQzNSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDg0IiBjeT0iNDQ2IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NzkiIGN5PSI0NTUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ3MiIgY3k9IjQ2NCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDY0IiBjeT0iNDcyIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNTUiIGN5PSI1NzYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM0MSIgY3k9IjU3MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzI3IiBjeT0iNTY3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMTQiIGN5PSI1NjEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMwMiIgY3k9IjU1MyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjkwIiBjeT0iNTQ1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNzgiIGN5PSI1MzUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI2OCIgY3k9IjUyNSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjU4IiBjeT0iNTE0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNDkiIGN5PSI1MDIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI0MiIgY3k9IjQ5MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjM1IiBjeT0iNDc3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMjkiIGN5PSI0NjMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIyNSIgY3k9IjQ0OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjIxIiBjeT0iNDM1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMTkiIGN5PSI0MjEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIxOCIgY3k9IjQwNiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjE4IiBjeT0iMzkxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMTkiIGN5PSIzNzciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIyMiIgY3k9IjM2MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjI2IiBjeT0iMzQ4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMzAiIGN5PSIzMzQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIzNiIgY3k9IjMyMSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjQzIiBjeT0iMzA4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNTEiIGN5PSIyOTUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI2MCIgY3k9IjI4NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjcwIiBjeT0iMjczIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyODAiIGN5PSIyNjMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI5MiIgY3k9IjI1NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzA0IiBjeT0iMjQ1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMTciIGN5PSIyMzgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMzMCIgY3k9IjIzMiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzQ0IiBjeT0iMjI3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNTgiIGN5PSIyMjMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM3MiIgY3k9IjIyMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzg3IiBjeT0iMjE4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MDEiIGN5PSIyMTgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQxNiIgY3k9IjIxOSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDMxIiBjeT0iMjIxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NDUiIGN5PSIyMjQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ1OSIgY3k9IjIyOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDczIiBjeT0iMjMzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0ODYiIGN5PSIyMzkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ5OCIgY3k9IjI0NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTEwIiBjeT0iMjU1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MjIiIGN5PSIyNjUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUzMiIgY3k9IjI3NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTQyIiBjeT0iMjg2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NTEiIGN5PSIyOTgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU1OCIgY3k9IjMxMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTY1IiBjeT0iMzIzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NzEiIGN5PSIzMzciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU3NSIgY3k9IjM1MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTc5IiBjeT0iMzY1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1ODEiIGN5PSIzNzkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU4MiIgY3k9IjM5NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTgyIiBjeT0iNDA5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1ODEiIGN5PSI0MjMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU3OCIgY3k9IjQzOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTc0IiBjeT0iNDUyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NzAiIGN5PSI0NjYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU2NCIgY3k9IjQ3OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTU3IiBjeT0iNDkyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NDkiIGN5PSI1MDUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU0MCIgY3k9IjUxNiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTMwIiBjeT0iNTI3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MjAiIGN5PSI1MzciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUwOCIgY3k9IjU0NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDk2IiBjeT0iNTU1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0ODMiIGN5PSI1NjIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ3MCIgY3k9IjU2OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDU2IiBjeT0iNTczIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NDIiIGN5PSI1NzciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQyOCIgY3k9IjU4MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDEzIiBjeT0iNTgyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzOTkiIGN5PSI1ODIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM4NCIgY3k9IjU4MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzY5IiBjeT0iNTc5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNTIiIGN5PSI1MTEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE0NiIgY3k9IjQ5NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTQwIiBjeT0iNDgxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMzYiIGN5PSI0NjUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEzMiIgY3k9IjQ0OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTMwIiBjeT0iNDMyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMjgiIGN5PSI0MTYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEyOCIgY3k9IjQwMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTI5IiBjeT0iMzgzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMzAiIGN5PSIzNjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEzMyIgY3k9IjM1MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTM2IiBjeT0iMzM1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNDAiIGN5PSIzMTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE0NiIgY3k9IjMwMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTUyIiBjeT0iMjg4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNTkiIGN5PSIyNzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE2NyIgY3k9IjI1OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTc2IiBjeT0iMjQ1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxODYiIGN5PSIyMzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE5NyIgY3k9IjIxOSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjA4IiBjeT0iMjA3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMjAiIGN5PSIxOTYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIzMyIgY3k9IjE4NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjQ2IiBjeT0iMTc2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNjAiIGN5PSIxNjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI3NCIgY3k9IjE1OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjg5IiBjeT0iMTUyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMDQiIGN5PSIxNDYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMxOSIgY3k9IjE0MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzM1IiBjeT0iMTM2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNTEiIGN5PSIxMzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM2OCIgY3k9IjEzMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzg0IiBjeT0iMTI4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MDAiIGN5PSIxMjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQxNyIgY3k9IjEyOSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDMzIiBjeT0iMTMwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NDkiIGN5PSIxMzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ2NSIgY3k9IjEzNiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDgxIiBjeT0iMTQwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0OTciIGN5PSIxNDYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUxMiIgY3k9IjE1MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTI3IiBjeT0iMTU5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NDEiIGN5PSIxNjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU1NSIgY3k9IjE3NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTY4IiBjeT0iMTg2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1ODEiIGN5PSIxOTciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU5MyIgY3k9IjIwOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjA0IiBjeT0iMjIwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2MTQiIGN5PSIyMzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYyNCIgY3k9IjI0NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjMzIiBjeT0iMjYwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NDEiIGN5PSIyNzQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY0OCIgY3k9IjI4OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjU0IiBjeT0iMzA0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NjAiIGN5PSIzMTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY2NCIgY3k9IjMzNSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjY4IiBjeT0iMzUxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NzAiIGN5PSIzNjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY3MiIgY3k9IjM4NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjcyIiBjeT0iNDAwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NzEiIGN5PSI0MTciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY3MCIgY3k9IjQzMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjY3IiBjeT0iNDQ5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NjQiIGN5PSI0NjUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY2MCIgY3k9IjQ4MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjU0IiBjeT0iNDk3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NDgiIGN5PSI1MTIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY0MSIgY3k9IjUyNyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjMzIiBjeT0iNTQxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2MjQiIGN5PSI1NTUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYxNCIgY3k9IjU2OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjAzIiBjeT0iNTgxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1OTIiIGN5PSI1OTMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU4MCIgY3k9IjYwNCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTY3IiBjeT0iNjE0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NTQiIGN5PSI2MjQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU0MCIgY3k9IjYzMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTI2IiBjeT0iNjQxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MTEiIGN5PSI2NDgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ5NiIgY3k9IjY1NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDgxIiBjeT0iNjYwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NjUiIGN5PSI2NjQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ0OSIgY3k9IjY2OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDMyIiBjeT0iNjcwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MTYiIGN5PSI2NzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQwMCIgY3k9IjY3MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzgzIiBjeT0iNjcxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNjciIGN5PSI2NzAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM1MSIgY3k9IjY2NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzM1IiBjeT0iNjY0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMTkiIGN5PSI2NjAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMwMyIgY3k9IjY1NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjg4IiBjeT0iNjQ4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNzMiIGN5PSI2NDEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI1OSIgY3k9IjYzMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjQ1IiBjeT0iNjI0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMzIiIGN5PSI2MTQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIxOSIgY3k9IjYwMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjA3IiBjeT0iNTkyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxOTYiIGN5PSI1ODAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE4NiIgY3k9IjU2NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTc2IiBjeT0iNTU0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNjciIGN5PSI1NDAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE1OSIgY3k9IjUyNiIgcj0iMC45Ii8+PC9nPjxnIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2VhZmNmZiIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoNDAwLDQwMCkiPjxjaXJjbGUgcj0iMzAwIiBzdHJva2Utd2lkdGg9IjEuMSIgc3Ryb2tlLW9wYWNpdHk9Ii4xMiIgc3Ryb2tlLWRhc2hhcnJheT0iMzQgMTYgOCAyMiIvPjxjaXJjbGUgcj0iMzM0IiBzdHJva2Utd2lkdGg9Ii45IiBzdHJva2Utb3BhY2l0eT0iLjA5IiBzdHJva2UtZGFzaGFycmF5PSIyMCAyOCA2IDE0Ii8+PGNpcmNsZSByPSIzNjgiIHN0cm9rZS13aWR0aD0iLjgiIHN0cm9rZS1vcGFjaXR5PSIuMDYiIHN0cm9rZS1kYXNoYXJyYXk9IjQ0IDIyIi8+PC9nPjxnIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQwMCw0MDApIj48Y2lyY2xlIHI9IjEzMCIgZmlsbD0idXJsKCNjKSIvPjxjaXJjbGUgcj0iNyIgZmlsbD0iI2ZmZiIgZmlsbC1vcGFjaXR5PSIuNSIvPjwvZz48L3N2Zz4="); }
/* motif asset is an inline SVG data URI generated in-theme (no third-party art) */
.ov-iris{
    -webkit-mask-image: radial-gradient(circle at 50% 50%, #000 24%, rgba(0,0,0,.55) 54%, transparent 76%);
    mask-image: radial-gradient(circle at 50% 50%, #000 30%, rgba(0,0,0,.7) 62%, transparent 86%);
    opacity:1;
}
.ov-hero-art::after{
    content:""; position:absolute; right:18%; top:24%; width:2px; height:2px; border-radius:50%;
    background: radial-gradient(circle, #ffffff 0 40%, transparent 72%);
    box-shadow:
        0 0 12px 2px rgba(178,222,250,.5),
        -140px 46px 0 -.6px rgba(255,255,255,.85),
        -300px -34px 0 -.7px rgba(198,226,252,.7),
        74px 150px 0 -.7px rgba(255,255,255,.6),
        -60px 208px 0 -.8px rgba(178,222,250,.55),
        210px 62px 0 -.8px rgba(255,255,255,.45);
}
.ov-hero::before{
    content:""; position:absolute; left:-120px; bottom:-190px; width:520px; height:420px;
    background: radial-gradient(52% 52% at 50% 50%, rgba(18,92,146,.30), rgba(18,92,146,0) 70%);
    filter: blur(26px); pointer-events:none;
}

/* quiet repeating element in section dividers */
.ov-sec{ position:relative; }
.ov-sec::before{
    content:""; position:absolute; right:0; left:0; top:-26px; height:1px;
    background: repeating-linear-gradient(90deg, rgba(140,210,246,.34) 0 1px, transparent 1px 6px);
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 34%, #000 66%, transparent);
    mask-image: linear-gradient(90deg, transparent, #000 34%, #000 66%, transparent);
}
.ov-sec::after{
    content:""; position:absolute; left:-120px; top:-150px; width:300px; height:300px;
    background-image: var(--ov-lens);
    background-size: contain; background-repeat: no-repeat; background-position: center;
    opacity:.22; pointer-events:none;
    -webkit-mask-image: radial-gradient(circle at 50% 50%, transparent 0 34%, #000 52% 74%, transparent 90%);
    mask-image: radial-gradient(circle at 50% 50%, transparent 0 34%, #000 52% 74%, transparent 90%);
}

/* splash: the lens is the centrepiece */
.stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
    background-image:
        var(--ov-lens),
        radial-gradient(560px 380px at 50% 2%, rgba(79,179,224,.16), rgba(79,179,224,0) 72%),
        radial-gradient(900px 900px at 50% 34%, rgba(238,244,248,.07), rgba(238,244,248,0) 70%),
        radial-gradient(1200px 800px at 50% 106%, rgba(16,86,132,.24), rgba(16,86,132,0) 74%);
    background-repeat: no-repeat;
    background-size: 1120px 1120px, auto, auto, auto;
    background-position: center 76px, center top, center top, center bottom;
}
h1.med-blue-heading{ text-shadow: 0 0 90px rgba(140,210,246,.30), 0 0 30px rgba(0,0,0,.55); }

@media (max-width: 900px){
    .stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
        background-size: 720px 720px, auto, auto, auto;
        background-position: center 196px, center top, center top, center bottom;
    }
    .ov-sec::after{ width:200px; height:200px; left:-76px; top:-100px; }
}
/* ============ v4: bigger, heavier copy / blue-teal / logo backdrop ============ */

/* --- copy: larger and heavier everywhere, still editorial --- */
.ov-wrap{ font-size:16px !important; }
.ov-wrap p, .ov-wrap li{
    font-size:16px !important; font-weight:400 !important; line-height:1.95 !important;
    color:#c3d2de !important;
}
.ov-wrap .ov-lead{
    font-size:18.5px !important; font-weight:400 !important; line-height:2 !important;
    color:#ccdae5 !important;
}
.ov-wrap .ov-hero-note{
    font-size:14px !important; font-weight:400 !important; color:#a2b5c5 !important;
}
.ov-wrap .ov-h1{ font-size:56px !important; font-weight:500 !important; line-height:1.24 !important; }
.ov-wrap .ov-h2{ font-size:34px !important; font-weight:600 !important; line-height:1.4 !important; }
.ov-wrap .ov-kicker{ font-size:13.5px !important; font-weight:700 !important; }
.ov-wrap .ov-eyebrow{ font-size:11.5px !important; font-weight:600 !important; letter-spacing:.14em !important; }
.ov-wrap .ov-card p{ font-size:16px !important; font-weight:400 !important; line-height:1.9 !important; }
.ov-wrap .ov-card .ov-idx{ font-size:10.5px !important; font-weight:600 !important; }
.ov-wrap .ov-step h4{ font-size:17.5px !important; font-weight:600 !important; }
.ov-wrap .ov-step p{ font-size:16px !important; font-weight:400 !important; }
.ov-wrap .ov-step-n{ font-size:15px !important; font-weight:500 !important; }
.ov-wrap .ov-row-l{ font-size:16px !important; font-weight:600 !important; }
.ov-wrap .ov-row-r{ font-size:16px !important; font-weight:400 !important; color:#c3d2de !important; }
.ov-wrap .ov-quote p{ font-size:22px !important; font-weight:400 !important; line-height:1.8 !important; }
.ov-wrap .ov-stat b{ font-size:34px !important; font-weight:300 !important; }
.ov-wrap .ov-stat span{ font-size:14px !important; font-weight:400 !important; color:#a2b5c5 !important; }
.ov-wrap .ov-stat i{ font-size:10px !important; font-weight:500 !important; color:#7c90a2 !important; }
.ov-wrap .ov-step code, .ov-wrap .ov-code{ font-size:13px !important; }
.ov-wrap .ov-tagline{ font-size:10.5px !important; letter-spacing:.3em !important; }

/* nav + step buttons */
[class*="st-key-ov_nav_"] button{ font-size:14.5px !important; font-weight:500 !important; }
[class*="st-key-ov_nav_"] button p{ font-size:14.5px !important; font-weight:500 !important; }
.stButton > button{ font-size:14.5px !important; font-weight:600 !important; }
.stButton > button p{ font-size:14.5px !important; font-weight:600 !important; }

/* clinical surfaces: stronger, never smaller */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label{
    font-size:14.5px !important; font-weight:500 !important; color:#ccd9e5 !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div{
    font-size:44px !important; font-weight:500 !important; color:#ffffff !important;
}
[data-testid="stMetricLabel"] p{ font-size:13.5px !important; font-weight:500 !important; color:#a9bccd !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span{ font-size:15px !important; font-weight:400 !important; }
[data-testid="stCaptionContainer"]{ font-size:13px !important; font-weight:400 !important; color:#9db0c0 !important; }
.med-card p[style*="19px"]{ font-size:20px !important; font-weight:500 !important; }
.med-card p[style*="17px"]{ font-size:18px !important; font-weight:400 !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, .stTextArea textarea{
    font-size:15.5px !important;
}

/* --- the wordmark: its own display face --- */
h1.med-blue-heading{
    font-family:'Cormorant Garamond','Instrument Serif',Georgia,serif !important;
    font-weight:500 !important; letter-spacing:.12em !important;
    font-size:76px !important; line-height:1.06 !important;
    text-shadow: 0 0 90px rgba(140,210,246,.22), 0 0 26px rgba(0,0,0,.5) !important;
}
h2.med-blue-heading{
    font-family:'Cormorant Garamond','Instrument Serif',Georgia,serif !important;
    font-weight:500 !important; letter-spacing:.02em !important;
    font-size:27px !important;
}
h3.med-blue-heading{ letter-spacing:0 !important; }

/* --- logo: no plate, a mark that fades into the page --- */
.logo-square-wrapper{
    position:relative !important;
    background: none !important;
}
/* halo lives on a soft circle of its own, so it can never show a box edge */
.logo-square-wrapper::before{
    content:''; position:absolute; left:50%; top:50%;
    width:560px; height:560px; transform:translate(-50%,-50%);
    border-radius:50%; pointer-events:none; z-index:0;
    background: radial-gradient(circle at 50% 50%, rgba(79,179,224,.15) 0%, rgba(79,179,224,.07) 42%, rgba(79,179,224,0) 70%) !important;
}
.logo-square-box{
    mix-blend-mode: screen !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    overflow: visible !important;
    z-index: auto !important;
}
/* screen blend keeps the page showing through, so a white or transparent
   logo background both disappear; no mask, so the blend stays live */
.logo-square-box img{
    width:100% !important; height:100% !important; padding:0 !important;
    object-fit: contain !important;
    filter: invert(1) hue-rotate(180deg) contrast(1.05) brightness(1.05) !important;
    -webkit-mask-image: linear-gradient(180deg, rgba(0,0,0,1) 0%, rgba(0,0,0,.95) 34%, rgba(0,0,0,.44) 70%, rgba(0,0,0,0) 94%);
    mask-image: linear-gradient(180deg, rgba(0,0,0,1) 0%, rgba(0,0,0,.95) 34%, rgba(0,0,0,.44) 70%, rgba(0,0,0,0) 94%);
}
/* --- lens never fights the copy --- */
.ov-hero{
    background-image:
        linear-gradient(270deg, rgba(4,10,16,.74) 0%, rgba(4,10,16,.34) 44%, rgba(4,10,16,0) 68%),
        radial-gradient(62% 96% at 88% -6%, rgba(79,179,224,.16), transparent 62%),
        radial-gradient(74% 120% at 26% -20%, rgba(160,208,240,.11), transparent 64%),
        linear-gradient(158deg,#061620 0%,#041019 52%,#020a10 100%) !important;
}
.stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
    background-image:
        linear-gradient(0deg, rgba(2,7,16,1) 0%, rgba(2,7,16,.86) 6%, rgba(2,7,16,0) 24%),
        radial-gradient(1020px 620px at 50% 63%, rgba(2,8,14,.9), rgba(2,8,14,.35) 62%, rgba(2,8,14,0) 82%),
        var(--ov-lens),
        radial-gradient(560px 380px at 50% 2%, rgba(79,179,224,.15), rgba(79,179,224,0) 72%),
        radial-gradient(900px 900px at 50% 34%, rgba(238,244,248,.06), rgba(238,244,248,0) 70%),
        radial-gradient(1200px 800px at 50% 106%, rgba(16,86,132,.26), rgba(16,86,132,0) 74%) !important;
    background-repeat: no-repeat !important;
    background-size: auto, auto, 1120px 1120px, auto, auto, auto !important;
    background-position: center bottom, center top, center 210px, center top, center top, center bottom !important;
}

/* --- narrow screens: rings leave the text alone --- */
@media (max-width: 780px){
    .ov-hero{
        padding: 30px 20px 180px 20px !important;
        background-image:
            linear-gradient(180deg, rgba(3,9,15,.66) 0%, rgba(3,9,15,.56) 44%, rgba(3,9,15,.2) 66%, rgba(3,9,15,0) 100%),
            radial-gradient(70% 60% at 50% 0%, rgba(79,179,224,.12), transparent 70%),
            linear-gradient(158deg,#061620 0%,#041019 52%,#020a10 100%) !important;
    }
    .ov-iris{
        top:auto !important; bottom:-250px !important;
        left:50% !important; margin-left:-260px !important;
        width:520px !important; height:520px !important; opacity:.55 !important;
    }
    .ov-plume{ display:none !important; }
    .ov-hero-art::after{ display:none !important; }
    .ov-hero::before{ display:none !important; }
    .stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
        background-size: auto, auto, 560px 560px, auto, auto, auto !important;
        background-position: center bottom, center top, center calc(100% + 10px), center top, center top, center bottom !important;
    }
    h1.med-blue-heading{ font-size:46px !important; letter-spacing:.08em !important; }
    h2.med-blue-heading{ font-size:22px !important; }
    .ov-wrap .ov-h1{ font-size:38px !important; }
    .ov-wrap .ov-h2{ font-size:26px !important; }
    .ov-wrap .ov-lead{ font-size:17px !important; }
    .ov-wrap p, .ov-wrap li{ font-size:15.5px !important; }
    .ov-wrap .ov-card p, .ov-wrap .ov-step p, .ov-wrap .ov-row-r{ font-size:15.5px !important; }
    .ov-wrap .ov-quote p{ font-size:19px !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div{ font-size:38px !important; }
}
/* =====================================================================
   الفيلم التعريفي: مشغّل بشكل هاتف، في منتصف الصفحة
   ===================================================================== */
.ov-film-intro .ov-lead{ max-width: 780px !important; }
.ov-film-intro .ov-h2{ margin-bottom: 12px !important; }

.st-key-ov_film{
    display: flex !important;
    justify-content: center !important;
    margin: 30px 0 0 0 !important;
    padding: 0 !important;
    background: none !important;
    border: none !important;
}
.st-key-ov_film [data-testid="stVideo"]{
    width: 360px !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    aspect-ratio: auto !important;
    border-radius: 26px !important;
    overflow: hidden !important;
    border: 1px solid rgba(198,220,238,.22) !important;
    background: #030d15 !important;
    box-shadow: 0 34px 80px rgba(0,0,0,.62),
                0 0 0 1px rgba(0,0,0,.45),
                0 0 110px rgba(79,179,224,.13) !important;
}
.st-key-ov_film [data-testid="stVideo"] video{
    width: 100% !important;
    height: auto !important;
    display: block !important;
    object-fit: contain !important;
    border-radius: 25px !important;
    background: #030d15 !important;
}
.ov-film-cap{
    text-align: center !important;
    font-size: 14px !important;
    font-weight: 400 !important;
    line-height: 1.9 !important;
    color: #93a8b8 !important;
    margin: 18px auto 0 auto !important;
    max-width: 640px !important;
}
.ov-film-missing{
    margin: 26px auto 0 auto !important;
    max-width: 520px !important;
    text-align: center !important;
    font-size: 14px !important;
    color: #c9a0a0 !important;
    border: 1px dashed rgba(198,220,238,.28) !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
}

@media (max-width: 780px){
    .st-key-ov_film{ margin-top: 22px !important; }
    .st-key-ov_film [data-testid="stVideo"]{
        width: 100% !important;
        max-width: 100% !important;
        border-radius: 18px !important;
        box-shadow: 0 22px 54px rgba(0,0,0,.6),
                    0 0 0 1px rgba(0,0,0,.45),
                    0 0 70px rgba(79,179,224,.10) !important;
    }
    .st-key-ov_film [data-testid="stVideo"] video{ border-radius: 17px !important; }
    .ov-film-cap{ font-size: 13.5px !important; }
}
</style>
""", unsafe_allow_html=True)
def render_centered_square_logo(size_px: int = 230):
    if not LOGO_B64:
        return
    st.markdown(
        f"""
        <div class="logo-square-wrapper">
            <div class="logo-square-box" style="width: {size_px}px; height: {size_px}px;">
                <img src="data:image/png;base64,{LOGO_B64}" alt="OrosVision AI Logo">
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------
# تحميل الموديل الحقيقي + قص تلقائي + CLAHE + Grad-CAM
# -------------------------------------------------------------
@st.cache_resource
def load_glaucoma_model(weights_path: str):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 1)
    )
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor):
        self.model.zero_grad()
        output = self.model(input_tensor)
        prob = torch.sigmoid(output)[0, 0].item()

        output[0, 0].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, prob

def auto_crop_fundus_region(pil_img: Image.Image, pad_ratio: float = 0.12) -> Image.Image:
    """
    قص تلقائي ذكي يركز على منطقة قاع العين (الأحمر/البرتقالي/الأصفر والأوعية)
    ويقلل ظهور الكشاف السفلي أو الخلفية الخارجية بدون تدخل يدوي.
    """
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red_mask1 = cv2.inRange(hsv, np.array([0, 65, 55]), np.array([25, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([155, 65, 55]), np.array([180, 255, 255]))
    warm_mask = cv2.bitwise_or(red_mask1, red_mask2)

    warm_mask[int(h * 0.82):, :] = 0
    warm_mask = cv2.medianBlur(warm_mask, 7)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    warm_mask = cv2.morphologyEx(warm_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(warm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        best_cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(best_cnt)
        if area > (h * w) * 0.015:
            x, y, bw, bh = cv2.boundingRect(best_cnt)
            cx = x + bw // 2
            cy = y + bh // 2
            side = int(max(bw, bh) * (1.0 + pad_ratio * 2.0))
            side = max(min(side, h, w), int(min(h, w) * 0.25))

            x1 = max(0, cx - side // 2)
            y1 = max(0, cy - side // 2)
            x2 = min(w, x1 + side)
            y2 = min(h, y1 + side)
            x1 = max(0, x2 - side)
            y1 = max(0, y2 - side)

            cropped = rgb[y1:y2, x1:x2]
            if cropped.size > 0:
                return Image.fromarray(cropped)

    side = int(min(h, w) * 0.52)
    cx = w // 2
    cy = int(h * 0.44)
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    return Image.fromarray(rgb[y1:y2, x1:x2])

def apply_clahe_rgb(pil_img: Image.Image, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> Image.Image:
    rgb = np.array(pil_img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_ch)
    merged = cv2.merge((cl, a_ch, b_ch))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def compute_three_way_breakdown(p_glaucoma: float):
    """
    يحسب:
    - احتمالية الجلوكوما (من الموديل)
    - احتمالية الحالة السليمة (1 - p_glaucoma)
    - مؤشر مراجعة / احتمالات أخرى: يرتفع عندما تكون النسبتان متقاربتين حول المنتصف (عدم حسم واضح)
    """
    p_normal_raw = 1.0 - p_glaucoma

    certainty = abs(p_glaucoma - 0.5) * 2.0
    ambiguity_weight = (1.0 - certainty) * 0.45

    other_review = ambiguity_weight
    glaucoma_adj = p_glaucoma * (1.0 - ambiguity_weight)
    normal_adj = p_normal_raw * (1.0 - ambiguity_weight)

    total = glaucoma_adj + normal_adj + other_review
    return {
        "glaucoma_pct": (glaucoma_adj / total) * 100.0,
        "normal_pct": (normal_adj / total) * 100.0,
        "other_pct": (other_review / total) * 100.0,
    }

def run_real_inference(pil_img: Image.Image, threshold: float = THRESHOLD, use_auto_crop: bool = True):
    model = load_glaucoma_model(WEIGHTS_PATH)
    grad_cam = GradCAM(model, model.layer4[-1])

    working_img = auto_crop_fundus_region(pil_img) if use_auto_crop else pil_img.convert("RGB")
    clahe_img = apply_clahe_rgb(working_img)
    resized_clahe = np.array(clahe_img.resize((224, 224)))
    inp = _preprocess(clahe_img).unsqueeze(0).to(DEVICE)

    with torch.enable_grad():
        cam, prob = grad_cam.generate(inp)

    pred_label = 1 if prob >= threshold else 0
    heatmap = cv2.resize(cam, (224, 224))
    colored_cam = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored_cam = cv2.cvtColor(colored_cam, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.55 * resized_clahe + 0.45 * colored_cam)

    breakdown = compute_three_way_breakdown(prob)

    return {
        "pred_label": pred_label,
        "prob": float(prob),
        "cropped_img": working_img.resize((224, 224)),
        "clahe_img": Image.fromarray(resized_clahe),
        "overlay_img": Image.fromarray(overlay),
        "glaucoma_pct": breakdown["glaucoma_pct"],
        "normal_pct": breakdown["normal_pct"],
        "other_pct": breakdown["other_pct"],
    }

# -------------------------------------------------------------

# =====================================================================
# [إضافة] محتوى الصفحات التعريفية
# كل الدوال هنا تُستدعى من قسم التوجيه في نهاية الملف فقط.
# لا يوجد أي تعديل على دوال التشخيص أو الموديل أو المعالجة.
# =====================================================================

OV_NAV_PAGES = [
    ("home", "الرئيسية"),
    ("glaucoma", "عن الجلوكوما"),
    ("how", "إزاي بيشتغل"),
    ("project", "المشروع والفريق"),
    ("research", "الأبحاث"),
    ("faq", "أسئلة شائعة"),
]

def ov_go(page_key: str):
    st.session_state.page = page_key
    st.rerun()

def ov_footer():
    st.markdown("""
<div class="ov-foot">
<div class="ov-foot-top">
<div class="ov-foot-brand">OrosVision AI<span>رُؤيةٌ تَستَبِقُ الظَّلام</span></div>
<div class="ov-foot-note">Clinical Intelligence Platform · نسخة أولية للعرض والبحث</div>
</div>
<div class="ov-foot-note">هذه المنصة أداة فرز مبدئي مساعدة للطبيب، وليست جهازًا طبيًا معتمدًا، ولا تُستخدم للتشخيص النهائي أو كبديل عن فحص العيون المتخصص.</div>
<div class="ov-foot-legal">© 2026 OrosVision AI</div>
</div>
""", unsafe_allow_html=True)

def _ov_film_section():
    st.markdown("""
<div class="ov-wrap"><div class="ov-film-intro">
<div class="ov-kicker">الفيلم التوعوي</div>
<div class="ov-h2">الجلوكوما كما يعيشها المريض</div>
<p class="ov-lead">يحكي الفيلم الجلوكوما من زاوية المريض، لا من زاوية الفحوصات: سارق صامت يأخذ البصر على مهل، بلا ألم ولا أعراض ظاهرة، ثم فحص كامل عند طبيب العيون يكشفه، وهو فحص لا يُوجع. والرسالة التي ينتهي إليها المقطع واحدة: لا تنتظر الأعراض، اطمئن مبكرًا.</p>
</div></div>
""", unsafe_allow_html=True)

    _ov_dir = os.path.dirname(os.path.abspath(__file__))
    _ov_mp4s = sorted([f for f in os.listdir(_ov_dir) if f.lower().endswith(".mp4")])
    if "orosvision_story.mp4" in _ov_mp4s:
        _ov_mp4s.remove("orosvision_story.mp4")
        _ov_mp4s.insert(0, "orosvision_story.mp4")
    _ov_film_path = os.path.join(_ov_dir, _ov_mp4s[0]) if _ov_mp4s else None
    if _ov_film_path:
        with st.container(key="ov_film"):
            st.video(_ov_film_path)
    else:
        st.markdown("""<div class="ov-wrap"><div class="ov-film-missing">لم يتم العثور على أي ملف فيديو <span dir="ltr">.mp4</span> بجانب ملف التطبيق.</div></div>""", unsafe_allow_html=True)

    st.markdown("""
<div class="ov-wrap"><p class="ov-film-cap">الفيلم التوعوي · 32 ثانية · نسخة أولية للعرض والبحث، وليست أداة تشخيص.</p></div>
""", unsafe_allow_html=True)

def ov_page_home():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">Explainable AI · شاشة فرز سريرية رقمية</div>
<div class="ov-h1">رُؤيةٌ تَستَبِقُ الظَّلام</div>
<p class="ov-lead">منصة ذكاء اصطناعي تفسيري تساعد طبيب العيون على قراءة صورة قاع العين في خطوات واضحة: قص تلقائي لمنطقة قاع العين، تحسين تباين موضعي، تقدير احتمالي بنموذج تعلّم عميق، وخريطة حرارية تُبيّن على أي جزء من الصورة استند النموذج، إلى جانب الملف الإكلينيكي وعوامل الخطورة، وقبل أن يصل المريض إلى فقدان بصر لا رجعة فيه.</p>
<p class="ov-hero-note">مخصّصة للاستخدام من قِبل الأطباء ومقدمي الرعاية الصحية في سياق الفرز والمراجعة، وليست أداة تشخيص ذاتي للأفراد.</p>
</div>

<div class="ov-stats">
<div class="ov-stat"><b>80 مليون</b><span>عدد المصابين بالجلوكوما حول العالم (النطاق المذكور في البوستر 76–80 مليون)</span><i>Quigley &amp; Broman, BJO 2006</i></div>
<div class="ov-stat"><b>111.8 مليون</b><span>العدد المتوقع للمصابين بحلول عام 2040</span><i>Tham et al., Ophthalmology 2014</i></div>
<div class="ov-stat"><b><span dir="ltr">&gt; 50%</span></b><span>نسبة الحالات غير المشخّصة عالميًا، وتصل إلى 90% في بعض الدول محدودة الموارد</span><i>تقديرات صحية عالمية</i></div>
<div class="ov-stat"><b>2 مليون</b><span>تقدير استرشادي لحالات الجلوكوما واعتلال العصب البصري في مصر</span><i>تقدير إقليمي استرشادي</i></div>
</div>
</div>
""", unsafe_allow_html=True)

    _ov_film_section()

    st.markdown("""
<div class="ov-wrap">
<div class="ov-sec">
<div class="ov-kicker">المشكلة</div>
<div class="ov-h2">الجلوكوما تسرق البصر بصمت، والكشف يتأخر</div>
<p class="ov-p">الجلوكوما هي السبب الأول للعمى الدائم غير القابل للعلاج، والثاني للعمى بشكل عام بعد المياه البيضاء. المشكلة أنها تبدأ بدون أعراض: يفقد المريض مجاله البصري المحيطي تدريجيًا، والمخ يكمّل الفراغ، فلا يلاحظ شيئًا حتى تصبح الرؤية المتبقية محدودة. وما يُفقد من ألياف العصب البصري لا يعود.</p>
<p class="ov-p">في الممارسة، تُتابع حالات الاشتباه بفحوصات مرجعية مثل التصوير المقطعي للتماسك البصري (OCT) عادةً كل 4 إلى 6 شهور، ومجال الرؤية، وقياس ضغط العين. لكن كثيرًا من المرضى يصلون في مراحل متأخرة، لأن الفحص المتخصص يحتاج وقتًا وتجهيزًا ووصولًا لا يتوفر للجميع بنفس الدرجة.</p>
</div>

<div class="ov-sec">
<div class="ov-kicker">ما تقدمه المنصة</div>
<div class="ov-h2">أربعة أجزاء في شاشة واحدة</div>
<div class="ov-grid-2">
<div class="ov-card"><span class="ov-idx">01</span><h4>ملف إكلينيكي مع الصورة</h4><p>الاسم أو كود الملف، والعمر، والجنس، وعوامل الخطورة (السكري، ارتفاع ضغط الدم، التاريخ العائلي)، والأدوية والملاحظات، تُعرض بجانب نتيجة الصورة، لأن تفسير النتيجة يتغير بوجود هذه العوامل.</p></div>
<div class="ov-card"><span class="ov-idx">02</span><h4>معالجة صورة تلقائية</h4><p>قص تلقائي لمنطقة قاع العين يستبعد الكشاف والانعكاسات السفلية، ثم تحسين تباين موضعي (CLAHE) على قناة الإضاءة فقط، لإبراز الأوعية الدموية والقرص البصري دون تشويه الألوان.</p></div>
<div class="ov-card"><span class="ov-idx">03</span><h4>تقدير احتمالي بعتبة معتمدة</h4><p>شبكة ResNet18 مُهيّأة لصورة واحدة، تُخرج احتمالًا واحدًا يقارن بعتبة 0.42 المعتمدة من مرحلة التحقق، بدلًا من رقم صامت بلا مرجع.</p></div>
<div class="ov-card"><span class="ov-idx">04</span><h4>تفسير بصري ومتابعة زمنية</h4><p>خريطة Grad-CAM تُظهر منطقة تركيز النموذج فوق صورة CLAHE، وتوزيع ثلاثي (جلوكوما / سليم / مراجعة)، ومقارنة بصرية بين فحص سابق وفحص أحدث.</p></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">المسار</div>
<div class="ov-h2">ثلاث خطوات داخل المنصة</div>
<div class="ov-steps">
<div class="ov-step"><div class="ov-step-n">1</div><div><h4>تسجيل الملف الإكلينيكي</h4><p>بيانات المريض الأساسية وعوامل الخطورة والملاحظات. هذه الخطوة شرط لبدء الفحص، لأن النتيجة تُقرأ في سياقها.</p></div></div>
<div class="ov-step"><div class="ov-step-n">2</div><div><h4>رفع صورة قاع العين</h4><p>صورة JPG أو PNG. يمكن تفعيل أو إلغاء القص التلقائي، ثم تُعرض ثلاث صور جنبًا إلى جنب: المنطقة المقصوصة، وبعد CLAHE، وخريطة التركيز البصري.</p></div></div>
<div class="ov-step"><div class="ov-step-n">3</div><div><h4>قراءة النتيجة والتفسير</h4><p>النسب الثلاثية، والعتبة، والاحتمال الخام، ورسالة توجيه إكلينيكي حسب الحالة، مع ملاحظة تلقائية إذا كانت عوامل الخطورة مسجّلة في الملف.</p></div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">لمن هذه المنصة</div>
<div class="ov-h2">أداة مساعدة، لا بديل</div>
<div class="ov-grid-3">
<div class="ov-card"><h4>أطباء العيون</h4><p>فرز سريع لصورة قاع العين قبل الفحص المرجعي، مع تفسير بصري يوضّح أساس النتيجة.</p></div>
<div class="ov-card"><h4>عيادات الفرز والرعاية الأولية</h4><p>تحديد الحالات التي تحتاج تحويلًا عاجلًا لفحص متخصص، بدلًا من الانتظار حتى ظهور الأعراض.</p></div>
<div class="ov-card"><h4>البحث والتعليم</h4><p>عرض شفاف لخط المعالجة والتفسير البصري، يمكن مناقشته وتطويره في سياق أكاديمي.</p></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-quote"><p>«الكشف المبكر يحمي أكثر من 90% من المرضى من فقدان البصر الدائم.»</p><span>وفقًا لتقديرات منظمة الصحة العالمية كما وردت في صفحة التوعية الطبية بالمنصة.</span></div>
</div>
</div>
""", unsafe_allow_html=True)

    _c1, _c2, _c3 = st.columns([1, 1, 1.2])
    with _c1:
        if st.button("ابدأ فحص مريض جديد", use_container_width=True, key="ov_home_cta_intake"):
            ov_go("intake")
    with _c2:
        if st.button("شوف خط المعالجة كامل", use_container_width=True, key="ov_home_cta_how"):
            ov_go("how")

def ov_page_glaucoma():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">توعية طبية · Medical Awareness</div>
<div class="ov-h1">عن الجلوكوما</div>
<p class="ov-lead">الجلوكوما ليست مرضًا واحدًا، بل مجموعة من اعتلالات العصب البصري تتشارك في نتيجة واحدة: فقدان تدريجي لألياف العصب البصري وخلايا الشبكية، يبدأ من أطراف المجال البصري ويتقدم نحو المركز. الفقدان الذي يحدث لا يمكن استرجاعه، لكن التقدم يمكن إبطاؤه، ولهذا يكون التوقيت هو الفارق كله.</p>
<p class="ov-hero-note">هذه الصفحة محتوى توعوي عام، ولا تُستخدم للتشخيص الذاتي. أي شك في الإصابة يحتاج فحصًا لدى طبيب عيون.</p>
</div>

<div class="ov-sec">
<div class="ov-kicker">لماذا تُسمّى اللص الصامت</div>
<div class="ov-h2">لا ألم، ولا علامة واضحة، ولا إنذار مبكر</div>
<p class="ov-p">في النوع الأكثر شيوعًا لا يشعر المريض بشيء في المراحل الأولى. يضيق المجال البصري المحيطي ببطء، ويستكمل المخ الصورة من محيطه، فيبدو الإبصار طبيعيًا. كثير من الحالات تُكتشف بالمصادفة في فحص روتيني، أو بعد أن يكون جزء من المجال البصري قد فُقد بالفعل.</p>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">العامل القابل للتعديل</div><div class="ov-row-r">ارتفاع ضغط العين (IOP) هو أهم عامل خطر يمكن التأثير عليه بالعلاج، لكن الجلوكوما قد تحدث مع ضغط طبيعي أيضًا، ولهذا لا يكفي قياس الضغط وحده لنفي المرض.</div></div>
<div class="ov-row"><div class="ov-row-l">ما يحدث في العصب</div><div class="ov-row-r">تلف تدريجي في ألياف العصب البصري يظهر في صورة قاع العين كتغيّر في مظهر القرص البصري (Optic Disc) وفي طبقة الألياف العصبية، ولهذا تُستخدم صور قاع العين في الفرز.</div></div>
<div class="ov-row"><div class="ov-row-l">النتيجة إن تُركت</div><div class="ov-row-r">فقدان مجال بصري متزايد حتى «الرؤية النفقية»، ثم فقدان البصر. العلاج يبطئ التقدم ويحافظ على ما تبقى، ولا يعيد ما فُقد.</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الأنواع</div>
<div class="ov-h2">خمسة أشكال رئيسية</div>
<div class="ov-grid-2">
<div class="ov-card"><h4>الجلوكوما مفتوحة الزاوية</h4><p>الأكثر شيوعًا. تتطور ببطء وبدون أعراض واضحة، وتُكتشف عادةً في فحص روتيني أو بعد تقدم الفقدان.</p></div>
<div class="ov-card"><h4>الجلوكوما مغلقة الزاوية</h4><p>قد تكون حادة ومصحوبة بألم شديد واحمرار وهالات حول الضوء وغثيان. هذه حالة طارئة تحتاج تدخلًا فوريًا.</p></div>
<div class="ov-card"><h4>الجلوكوما ضغط طبيعي</h4><p>يحدث تلف العصب البصري رغم أن ضغط العين في المدى الطبيعي، ويرتبط غالبًا بعوامل وعائية أو تشنجية.</p></div>
<div class="ov-card"><h4>الجلوكوما الثانوية</h4><p>تنتج عن سبب آخر: التهاب داخل العين، استخدام طويل للستيرويدات، السكري، أو انسداد الأوردة الشبكية.</p></div>
<div class="ov-card"><h4>الجلوكوما الخلقية واليافعة</h4><p>أنواع تظهر في الطفولة أو الشباب، وتحتاج تقييمًا متخصصًا مبكرًا لأن أثرها على العصب يبدأ من عمر صغير.</p></div>
<div class="ov-card"><h4>لماذا يهم التصنيف</h4><p>لأن مسار العلاج يختلف: القطرات والليزر والجراحة تُختار حسب النوع ودرجة التقدم وضغط العين المستهدف لكل مريض.</p></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">عوامل الخطورة</div>
<div class="ov-h2">من يحتاج فحصًا دوريًا</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">العمر 40 عامًا أو أكثر</div><div class="ov-row-r">ارتفاع معدل الإصابة مع التقدم في العمر، ولهذا يُنصح بفحص دوري منتظم بعد الأربعين.</div></div>
<div class="ov-row"><div class="ov-row-l">تاريخ عائلي للإصابة</div><div class="ov-row-r">وجود إصابة بين الأقارب من الدرجة الأولى يرفع الخطورة بشكل واضح، ويستدعي فحصًا أبكر.</div></div>
<div class="ov-row"><div class="ov-row-l">مرض السكري</div><div class="ov-row-r">يرتبط باعتلال الشبكية السكري وبزيادة خطر الجلوكوما، ويحتاج متابعة قاع عين منتظمة.</div></div>
<div class="ov-row"><div class="ov-row-l">ارتفاع ضغط العين (IOP)</div><div class="ov-row-r">أهم عامل خطر قابل للتعديل، ويُقاس في العيادة ويُتابع معه سمك القرنية.</div></div>
<div class="ov-row"><div class="ov-row-l">قصر النظر الشديد</div><div class="ov-row-r">يرتبط بتغيّرات في شكل العين وزيادة خطر الإصابة، خصوصًا مع ارتفاع العبء المتوقع في السنوات القادمة.</div></div>
<div class="ov-row"><div class="ov-row-l">قرنية رقيقة أو ضغط دم غير مستقر</div><div class="ov-row-r">تؤثر على دقة قراءة ضغط العين وعلى تروية العصب البصري، وتُؤخذ في الاعتبار عند التقييم.</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الأعراض</div>
<div class="ov-h2">ما يظهر في كل مرحلة</div>
<div class="ov-grid-3">
<div class="ov-card"><h4>مرحلة مبكرة</h4><p>لا أعراض. الفحص هو الطريقة الوحيدة للكشف، وغالبًا تظهر تغيّرات في القرص البصري قبل أي شكوى من المريض.</p></div>
<div class="ov-card"><h4>مرحلة متوسطة</h4><p>فقدان في المجال البصري المحيطي، صعوبة في الرؤية الليلية أو في تقدير المسافات، وإحساس بأن «شيئًا ما ناقص» في الرؤية.</p></div>
<div class="ov-card"><h4>مرحلة متقدمة</h4><p>رؤية نفقية: يبقى مجال ضيق في المركز، ويصبح التنقل والقراءة صعبًا. ما فُقد في هذه المرحلة لا يعود.</p></div>
</div>
<div class="ov-alert"><b>علامات تحتاج طوارئ فورًا</b><p>ألم شديد ومفاجئ في العين أو الجبهة، احمرار واضح، هالات ملوّنة حول الأضواء، غثيان أو قيء، وتراجع سريع في الإبصار. هذه صورة محتملة لجلوكوما مغلقة الزاوية الحادة وتحتاج تدخلًا طبيًا عاجلًا، لا انتظارًا.</p></div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الكشف والعلاج</div>
<div class="ov-h2">كيف يتم التشخيص، وكيف يُدار المرض</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">قياس ضغط العين</div><div class="ov-row-r">الخطوة الأولى والأشهر، لكنها ليست كافية وحدها: جزء من الحالات يحدث مع ضغط طبيعي.</div></div>
<div class="ov-row"><div class="ov-row-l">فحص القرص البصري</div><div class="ov-row-r">تقييم شكل القرص البصري وحجم التجويف وحدود الألياف العصبية، ويُدعَم بصور قاع العين.</div></div>
<div class="ov-row"><div class="ov-row-l">التصوير المقطعي للتماسك البصري (OCT)</div><div class="ov-row-r">قياس سماكة طبقة الألياف العصبية الشبكية، ويُستخدم للمتابعة عادةً كل 4 إلى 6 شهور.</div></div>
<div class="ov-row"><div class="ov-row-l">مجال الرؤية</div><div class="ov-row-r">خريطة وظيفية لمدى الإبصار في المحيط، وتكشف الفقدان قبل أن يلاحظه المريض.</div></div>
<div class="ov-row"><div class="ov-row-l">فحص زاوية العين</div><div class="ov-row-r">Gonioscopy لتحديد نوع الجلوكوما (مفتوحة أو مغلقة)، وهو ما يحدد خطة العلاج.</div></div>
<div class="ov-row"><div class="ov-row-l">العلاج</div><div class="ov-row-r">قطرات لتقليل إنتاج السائل أو زيادة تصريفه، ثم الليزر (مثل SLT أو فتح الزاوية)، ثم الجراحة عند الحاجة. الهدف هو إبطاء التقدم والحفاظ على المجال البصري المتبقي.</div></div>
</div>
<div class="ov-note">صور قاع العين، وهي مدخل هذه المنصة، تُستخدم للفرز والمتابعة البصرية، ولا تُغني عن OCT ومجال الرؤية وقياس ضغط العين في تأكيد التشخيص أو متابعته.</div>
</div>
</div>
""", unsafe_allow_html=True)

def ov_page_how():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">AI Pipeline · خط المعالجة</div>
<div class="ov-h1">إزاي بيشتغل</div>
<p class="ov-lead">من الصورة الخام إلى نتيجة قابلة للقراءة، بست خطوات محددة. كل خطوة لها سبب، وكل سبب يمكن مناقشته: لماذا نقتص؟ لماذا نحسّن التباين؟ لماذا نعرض ثلاثة أرقام بدل رقم واحد؟ ولماذا نضع خريطة حرارية بجانب النتيجة؟</p>
<p class="ov-hero-note">الوصف هنا يطابق خط المعالجة الفعلي في المنصة: نفس ترتيب الخطوات ونفس المعاملات المستخدمة في الكود.</p>
</div>

<div class="ov-sec">
<div class="ov-kicker">الخطوات</div>
<div class="ov-h2">ست خطوات من الصورة إلى النتيجة</div>
<div class="ov-steps">
<div class="ov-step"><div class="ov-step-n">1</div><div><h4>التسجيل الإكلينيكي وعوامل الخطورة</h4><p>قبل الصورة: الاسم أو كود الملف، والعمر، والجنس، والسكري، وارتفاع ضغط الدم، والتاريخ العائلي، والأدوية والملاحظات. <b>السبب:</b> النموذج يقرأ صورة، لكن الطبيب يقرأ مريضًا. النتيجة نفسها تعني شيئًا مختلفًا مع وجود سكري أو تاريخ عائلي، ولهذا تُعرض هذه العوامل بجانب النتيجة وتُضاف ملاحظة تلقائية عند تسجيلها.</p></div></div>
<div class="ov-step"><div class="ov-step-n">2</div><div><h4>القص التلقائي لمنطقة قاع العين</h4><p>تُحوَّل الصورة إلى مساحة HSV، ويُبنى قناع للمنطقة الدافئة (أحمر/برتقالي/أصفر) الممثلة لقاع العين، مع استبعاد أسفل الصورة (آخر 18%) لتقليل أثر الكشاف والانعكاسات. يُنقّى القناع بـ <span class="ov-code">medianBlur(7)</span> ثم إغلاق مورفولوجي بنواة بيضاوية 15×15، ويُختار أكبر محيط تتجاوز مساحته 1.5% من مساحة الصورة، ويُقص حوله مربع بهامش 12%. <b>السبب:</b> صورة موبايل فيها خلفية وكشاف تُشتّت النموذج؛ القص يوحّد ما يراه ويقرّب الصورة من صور التدريب.</p></div></div>
<div class="ov-step"><div class="ov-step-n">3</div><div><h4>تحسين التباين الموضعي (CLAHE)</h4><p>تحويل إلى فضاء LAB، ثم تطبيق CLAHE على قناة الإضاءة L فقط بمعامل <span class="ov-code">clipLimit=2.0</span> وشبكة <span class="ov-code">8×8</span>. <b>السبب:</b> إبراز الأوعية الدموية والقرص البصري في الصور منخفضة الإضاءة أو الملتقطة بكاميرا هاتف، مع الحفاظ على الألوان كما هي، لأن التعديل على قنوات اللون يغيّر ملامح قد يعتمد عليها النموذج.</p></div></div>
<div class="ov-step"><div class="ov-step-n">4</div><div><h4>التحضير للإدخال</h4><p>تغيير الحجم إلى 224×224، تحويل إلى Tensor، وتطبيع بمعاملات ImageNet. <b>السبب:</b> هذا هو الشكل الذي تدرّب عليه النموذج؛ أي اختلاف في الحجم أو التطبيع يجعل الإدخال خارج التوزيع الذي يعرفه.</p></div></div>
<div class="ov-step"><div class="ov-step-n">5</div><div><h4>التقدير الاحتمالي بـ ResNet18</h4><p>شبكة ResNet18 بطبقة أخيرة مخصّصة: <span class="ov-code">Dropout(0.3)</span> ثم <span class="ov-code">Linear(in_features, 1)</span>، تعمل على GPU إن توفرت وإلا على المعالج. المخرج يمرّ عبر sigmoid ليصبح احتمالًا واحدًا، يُقارن بعتبة <span class="ov-code">0.42</span> المعتمدة من مرحلة التحقق. <b>السبب:</b> العتبة ليست 0.5 افتراضيًا؛ هي ناتج ضبط على بيانات التحقق لتوازن بين تفويت الحالات وتنبيهات كاذبة في سياق الفرز.</p></div></div>
<div class="ov-step"><div class="ov-step-n">6</div><div><h4>التفسير البصري والتوزيع الثلاثي</h4><p>خريطة Grad-CAM من الطبقة <span class="ov-code">layer4[-1]</span> عبر hooks على التدرجات، تُلوّن بـ COLORMAP_JET وتُدمج فوق صورة CLAHE بنسبة 55% للصورة و45% للخريطة. وبالتوازي يُحسب التوزيع الثلاثي: جلوكوما، سليم، ومراجعة/أسباب أخرى. <b>السبب:</b> النتيجة بدون تفسير غير قابلة للمراجعة؛ والخريطة تُظهر أين نظر النموذج، فيستطيع الطبيب الحكم إن كان التركيز منطقيًا على قاع العين والقرص البصري أم لا.</p></div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">قراءة الأرقام</div>
<div class="ov-h2">إيه معنى النسب الثلاثة</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">احتمالية جلوكوما</div><div class="ov-row-r">حصة الاحتمال الخام بعد تعديلها بمعامل عدم الحسم. كلما كان الاحتمال الخام بعيدًا عن المنتصف، كانت هذه النسبة أوضح.</div></div>
<div class="ov-row"><div class="ov-row-l">احتمالية سليم</div><div class="ov-row-r">مكمّل الاحتمال الخام (1 − p) بعد التعديل نفسه، ويُعرض منفصلًا حتى لا يُقرأ الرقم الأول كأنه القرار الوحيد.</div></div>
<div class="ov-row"><div class="ov-row-l">مراجعة / أسباب أخرى</div><div class="ov-row-r">مؤشر يرتفع كلما اقترب الاحتمال الخام من المنتصف (0.5). يحسب المنطق درجة اليقين كـ <span class="ov-code">abs(p − 0.5) × 2</span>، ثم وزن عدم الحسم كـ <span class="ov-code">(1 − اليقين) × 0.45</span>. فائدته أن الحالة الحدّية تظهر كحالة تحتاج مراجعة، لا كحالة «سليمة» أو «مريضة» بثقة زائفة.</div></div>
<div class="ov-row"><div class="ov-row-l">العتبة 0.42</div><div class="ov-row-r">إذا كان الاحتمال الخام ≥ 0.42 تُصنَّف الحالة كاشتباه جلوكوما وتظهر رسالة تنبيه. وإذا كان أقل من العتبة لكن مؤشر المراجعة ≥ 25% تظهر رسالة تحذير بعدم الحسم بدل رسالة التطمين.</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">شفافية</div>
<div class="ov-h2">ما أظهرته التجارب الأولية</div>
<p class="ov-p">في تجارب المشروع: صورة قاع عين حقيقية مباشرة أعطت احتمالًا خامًا 0.9999 مع تركيز واضح على منطقة القرص البصري. أما صور البروتوتايب المقصوصة تلقائيًا فتراوحت احتمالاتها الخام بين 0.5637 و0.7325، وكلها أعلى من العتبة، وكان التركيز البصري ممتدًا على منطقة قاع العين. مثالان من التوزيع الثلاثي: 34.2% جلوكوما / 26.5% سليم / 39.3% مراجعة، و55.6% / 20.3% / 24.1%.</p>
<div class="ov-note">هذه أرقام تجارب تشغيلية على عدد محدود من الصور، وليست مقاييس دقة (Accuracy/Sensitivity/Specificity). مقياس الدقة يحتاج مجموعة اختبار مسماة ومستقلة، ولم يُوثَّق بعد في هذا الإصدار. انخفاض الاحتمال في صور البروتوتايب مقارنة بالصورة المباشرة متوقع، بسبب إضاءة الطباعة وانعكاسات العدسة.</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الحدود</div>
<div class="ov-h2">ما لا تفعله المنصة</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">ليست تشخيصًا</div><div class="ov-row-r">النتيجة فرز مبدئي مساعد، والقرار السريري يبقى للطبيب بعد الفحص المرجعي.</div></div>
<div class="ov-row"><div class="ov-row-l">لا تُغني عن الفحوصات المرجعية</div><div class="ov-row-r">لا تُستخدم بديلًا عن OCT أو مجال الرؤية أو قياس ضغط العين أو فحص الزاوية.</div></div>
<div class="ov-row"><div class="ov-row-l">حساسة لجودة الصورة</div><div class="ov-row-r">صورة ضبابية أو شديدة الإضاءة أو مصوّرة من شاشة تقلّل موثوقية النتيجة. الصورة المباشرة أفضل من صورة معاد تصويرها.</div></div>
<div class="ov-row"><div class="ov-row-l">الأداء خارج بيانات التدريب</div><div class="ov-row-r">النموذج مُدرَّب ومُعاد ضبطه على مجموعة محددة من صور قاع العين المحسّنة. أداؤه على مجموعات خارجية أو أجهزة تصوير مختلفة لم يُوثَّق بعد في هذا الإصدار.</div></div>
<div class="ov-row"><div class="ov-row-l">ليست جهازًا طبيًا معتمدًا</div><div class="ov-row-r">النسخة الحالية نموذج أولي للعرض والبحث، وليست معتمدة للاستخدام التشخيصي في الممارسة السريرية.</div></div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

def ov_page_project():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">المشروع · Project</div>
<div class="ov-h1">المشروع والفريق</div>
<p class="ov-lead">بدأ المشروع من سؤال عملي: لماذا تُكتشف الجلوكوما غالبًا بعد أن يكون جزء من البصر قد فُقد؟ والإجابة لم تكن «نحتاج خوارزمية أفضل» بقدر ما كانت «نحتاج أن يصل التقييم الأولي إلى اللحظة التي تكون فيها الصورة في اليد». من هنا جاء الشكل الحالي: ملف إكلينيكي، وصورة، وتقدير احتمالي، وتفسير بصري، في شاشة واحدة.</p>
</div>

<div class="ov-sec">
<div class="ov-kicker">الرسالة والرؤية</div>
<div class="ov-h2">ما نعمل من أجله</div>
<div class="ov-grid-2">
<div class="ov-card"><h4>الرسالة</h4><p>تقليل فجوة التأخير في الكشف عن الجلوكوما عبر أداة فرز رقمية بسيطة وشفافة، تُستخدم بجانب الطبيب لا بدلًا منه، وتوضّح أساس كل نتيجة بدلًا من تقديم رقم مغلق.</p></div>
<div class="ov-card"><h4>الرؤية</h4><p>أن يصبح التقييم الأولي لصورة قاع العين خطوة سريعة ومتاحة في العيادات والمراكز محدودة الموارد، بحيث تتحول الحالات المشتبه بها إلى مسار متخصص أسرع.</p></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">المبادئ</div>
<div class="ov-h2">أربعة مبادئ تحكم القرارات</div>
<div class="ov-grid-2">
<div class="ov-card"><span class="ov-idx">01</span><h4>الشفافية قبل الدقة الظاهرة</h4><p>كل نتيجة تأتي مع خريطة تُظهر منطقة تركيز النموذج ومع توزيع ثلاثي. لا نعرض رقمًا واحدًا يبدو قاطعًا بينما هو ليس كذلك.</p></div>
<div class="ov-card"><span class="ov-idx">02</span><h4>السلامة قبل الاستعراض</h4><p>المنصة فرز مبدئي وليست تشخيصًا. النصوص داخل المنصة تُذكّر بذلك، والرسائل تفرّق بين الاشتباه والحالة غير الحاسمة والحالة التي تميل للسليمة.</p></div>
<div class="ov-card"><span class="ov-idx">03</span><h4>البساطة في التشغيل</h4><p>أقل عدد خطوات ممكن: ملف، صورة، نتيجة. لا إعدادات تقنية مطلوبة من الطبيب، وخيار القص التلقائي متاح لمن يريد التحكم فيه.</p></div>
<div class="ov-card"><span class="ov-idx">04</span><h4>احترام بيانات المريض</h4><p>الصور تُعالَج داخل جلسة التشغيل نفسها، ولا تُرسل إلى خدمة خارجية. بيانات الملف الإكلينيكي تبقى في الجلسة ولا تُكتب إلى قاعدة بيانات في هذا الإصدار.</p></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">المرحلة الحالية</div>
<div class="ov-h2">ما هو مبنيّ فعليًا الآن</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">النموذج</div><div class="ov-row-r">ResNet18 مُهيّأة لصورة واحدة، مُدرَّبة ومُعاد ضبطها على صور قاع العين المحسّنة بـ CLAHE، بأوزان محفوظة في <span class="ov-code">best_glaucoma_clahe_finetuned.pth</span>، وعتبة تشغيل 0.42.</div></div>
<div class="ov-row"><div class="ov-row-l">خط المعالجة</div><div class="ov-row-r">قص تلقائي لمنطقة قاع العين، تحسين تباين CLAHE على قناة الإضاءة، تطبيع ImageNet، وتفسير بصري Grad-CAM، وكلها تعمل داخل المنصة.</div></div>
<div class="ov-row"><div class="ov-row-l">الواجهة</div><div class="ov-row-r">تطبيق Streamlit متجاوب: شاشة بداية، تسجيل إكلينيكي، فحص لحظي، متابعة زمنية، وتوعية طبية، بالإضافة إلى صفحات تعريفية للمشروع.</div></div>
<div class="ov-row"><div class="ov-row-l">ما لم يكتمل بعد</div><div class="ov-row-r">التقييم السريري مع أطباء عيون، والتحقق على مجموعة بيانات خارجية أكبر، وتوثيق مقاييس دقة منشورة.</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الفريق</div>
<div class="ov-h2">كيف يتوزع العمل</div>
<div class="ov-grid-2">
<div class="ov-card"><h4>البحث الطبي والمحتوى</h4><p>جمع الحقائق المرجعية عن الجلوكوما، وصياغة محتوى التوعية، ومراجعة دقة المصطلحات والأرقام المذكورة في المنصة.</p></div>
<div class="ov-card"><h4>النموذج والتقييم</h4><p>تدريب ResNet18 وإعادة ضبطه على الصور المحسّنة، وتحديد العتبة من مرحلة التحقق، وتوثيق نتائج التجارب.</p></div>
<div class="ov-card"><h4>التطوير والواجهة</h4><p>بناء تطبيق Streamlit، وربط خط المعالجة، وتنظيم الصفحات وتجربة الاستخدام على الشاشات المختلفة.</p></div>
<div class="ov-card"><h4>التوثيق والعرض</h4><p>إعداد التقرير العلمي والبوستر وشرح خط المعالجة، وتجهيز المادة التي تُقدَّم للمراجعة الأكاديمية.</p></div>
</div>
<div class="ov-note">أسماء أعضاء الفريق وبيانات التواصل الرسمي تُضاف عند النشر النهائي. لم تُكتب هنا أسماء أو بريد تواصل لتجنّب أي معلومة غير مؤكدة.</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">التقنيات</div>
<div class="ov-h2">ما بُني به المشروع</div>
<div class="ov-tags">
<span class="ov-tag">Streamlit</span>
<span class="ov-tag">PyTorch</span>
<span class="ov-tag">torchvision · ResNet18</span>
<span class="ov-tag">OpenCV</span>
<span class="ov-tag">NumPy</span>
<span class="ov-tag">Pillow</span>
<span class="ov-tag">Grad-CAM</span>
<span class="ov-tag">CLAHE</span>
</div>
</div>
</div>
""", unsafe_allow_html=True)

def ov_page_research():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">البحث · Research &amp; Roadmap</div>
<div class="ov-h1">الأبحاث وخريطة الطريق</div>
<p class="ov-lead">المشروع مبني على أسئلة محددة قابلة للفحص، لا على «استخدام الذكاء الاصطناعي في الطب» كعنوان عام. كل سؤال من الأسئلة التالية ارتبط بقرار تقني داخل المنصة، وكل مرحلة في خريطة الطريق تحدد ما تبقّى قبل أي استخدام سريري.</p>
</div>

<div class="ov-sec">
<div class="ov-kicker">الأسئلة البحثية</div>
<div class="ov-h2">أربعة أسئلة تقود التطوير</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">1. هل يحسّن CLAHE التمييز؟</div><div class="ov-row-r">هل يؤدي تحسين التباين الموضعي على قناة الإضاءة فقط إلى تحسين قدرة النموذج على التمييز في صور قاع العين منخفضة الجودة أو الملتقطة بكاميرا هاتف؟ ولهذا دُرِّب النموذج وأُعيد ضبطه على صور محسّنة بـ CLAHE تحديدًا.</div></div>
<div class="ov-row"><div class="ov-row-l">2. هل ينظر النموذج في المكان الصحيح؟</div><div class="ov-row-r">هل تركيز Grad-CAM يقع فعليًا على منطقة قاع العين والقرص البصري، أم على حواف الصورة أو الانعكاسات؟ هذه هي وظيفة الخريطة الحرارية: كشف الاعتماد على إشارات غير طبية.</div></div>
<div class="ov-row"><div class="ov-row-l">3. هل يقلل التوزيع الثلاثي الثقة الزائفة؟</div><div class="ov-row-r">هل عرض «مراجعة / أسباب أخرى» بجانب النسبتين يمنع قراءة الحالة الحدّية كقرار قاطع؟ الفكرة أن غياب الحسم معلومة سريرية، لا فراغ يجب ملؤه برقم.</div></div>
<div class="ov-row"><div class="ov-row-l">4. هل تضيف المقارنة الزمنية قيمة؟</div><div class="ov-row-r">هل مقارنة صورتين (سابقة وأحدث) بعد القص وCLAHE تساعد الطبيب على ملاحظة التغيّر بدل الاعتماد على صورة واحدة معزولة؟</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">خريطة الطريق</div>
<div class="ov-h2">ست مراحل، وما أُنجز منها</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">1 · خط المعالجة</div><div class="ov-row-r">بناء القص التلقائي وتحسين التباين والتحضير للإدخال. <b>مُنجز.</b></div></div>
<div class="ov-row"><div class="ov-row-l">2 · النموذج والعتبة</div><div class="ov-row-r">تدريب ResNet18 وإعادة ضبطه على الصور المحسّنة، وتحديد العتبة 0.42 من مرحلة التحقق. <b>مُنجز.</b></div></div>
<div class="ov-row"><div class="ov-row-l">3 · التفسير البصري</div><div class="ov-row-r">دمج Grad-CAM والتوزيع الثلاثي والمتابعة الزمنية داخل الواجهة. <b>مُنجز.</b></div></div>
<div class="ov-row"><div class="ov-row-l">4 · تقييم سريري</div><div class="ov-row-r">مراجعة النتائج مع أطباء عيون، وقياس مدى اتفاق التقييم الآلي مع القراءة المتخصصة على حالات حقيقية. <b>قادم.</b></div></div>
<div class="ov-row"><div class="ov-row-l">5 · تحقق خارجي</div><div class="ov-row-r">اختبار على مجموعة بيانات مستقلة وأجهزة تصوير مختلفة، ونشر مقاييس دقة قابلة للمقارنة. <b>قادم.</b></div></div>
<div class="ov-row"><div class="ov-row-l">6 · النشر والاعتماد</div><div class="ov-row-r">متطلبات الجهاز الطبي، وحماية البيانات، والموافقات الأخلاقية قبل أي استخدام خارج نطاق البحث. <b>قادم.</b></div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">الخصوصية والأخلاقيات</div>
<div class="ov-h2">قواعد التعامل مع بيانات المرضى</div>
<div class="ov-rows">
<div class="ov-row"><div class="ov-row-l">المعالجة داخل الجلسة</div><div class="ov-row-r">الصور تُعالَج في نفس جلسة التشغيل ولا تُرسل إلى خدمة خارجية، والبيانات المدخلة تبقى في الجلسة ولا تُكتب إلى قاعدة بيانات في هذا الإصدار.</div></div>
<div class="ov-row"><div class="ov-row-l">الموافقة قبل الاستخدام البحثي</div><div class="ov-row-r">أي استخدام لصور المرضى في تدريب إضافي أو نشر بحثي يحتاج موافقة مستنيرة وإخفاء هوية مسبق.</div></div>
<div class="ov-row"><div class="ov-row-l">الشفافية في الحدود</div><div class="ov-row-r">المنصة تعلن أنها نموذج أولي، وأن أداءها خارج بيانات التدريب لم يُوثَّق بعد، بدلًا من عرض أرقام دقة غير متحققة.</div></div>
<div class="ov-row"><div class="ov-row-l">عدم إحلال القرار الطبي</div><div class="ov-row-r">لا تُستخدم مخرجات المنصة كقرار نهائي، ولا تُبلَّغ للمريض كتشخيص، ولا تُستبدل بها الفحوصات المرجعية.</div></div>
</div>
</div>

<div class="ov-sec">
<div class="ov-kicker">المراجع</div>
<div class="ov-h2">المصادر العلمية المعتمدة</div>
<ol class="ov-refs">
<li>Tham YC, Li X, Wong TY, Quigley HA, Aung T, Cheng CY. Global prevalence of glaucoma and projections of glaucoma burden through 2040: a systematic review and meta-analysis. <i>Ophthalmology</i>. 2014;121(11):2081-2090.</li>
<li>Quigley HA, Broman AT. The number of people with glaucoma worldwide in 2010 and 2020. <i>British Journal of Ophthalmology</i>. 2006;90(3):262-267.</li>
<li>World Health Organization. Blindness and vision impairment: fact sheet.</li>
<li>He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. <i>CVPR</i>. 2016.</li>
<li>Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. <i>ICCV</i>. 2017.</li>
<li>Zuiderveld K. Contrast Limited Adaptive Histogram Equalization. <i>Graphics Gems IV</i>. 1994.</li>
</ol>
<div class="ov-note">الأرقام المذكورة في المنصة (نحو 76–80 مليون مصاب حاليًا، و111.8 مليون بحلول 2040، ونسبة الحالات غير المشخّصة) منسوبة إلى المصادر أعلاه. أما تقدير نحو 2 مليون حالة في مصر فهو تقدير إقليمي استرشادي، وليس إحصاءً رسميًا.</div>
</div>
</div>
""", unsafe_allow_html=True)

def ov_page_faq():
    st.markdown("""
<div class="ov-wrap">
<div class="ov-hero"><div class="ov-hero-art"><span class="ov-iris"></span><span class="ov-plume"></span><span class="ov-mark ov-mark-a"></span><span class="ov-mark ov-mark-b"></span><span class="ov-mark ov-mark-c"></span><span class="ov-tagline">OrosVision · 2026</span></div>
<div class="ov-eyebrow">الأسئلة الشائعة · FAQ</div>
<div class="ov-h1">أسئلة شائعة</div>
<p class="ov-lead">أكثر الأسئلة التي تُطرح عن المنصة: ماذا تفعل بالضبط، وماذا لا تفعل، وكيف تُقرأ نتيجتها. الإجابات مكتوبة بنفس الحدود المعلنة داخل التطبيق، بدون تهويل وبدون تطمين زائد.</p>
</div>
</div>
""", unsafe_allow_html=True)

    _faq = [
        (
            "هل المنصة تشخّص الجلوكوما؟",
            "لا. المنصة أداة فرز مبدئي تعطي تقديرًا احتماليًا بناءً على صورة قاع العين، مع تفسير بصري يوضح أين نظر النموذج. التشخيص يتم بفحص طبيب عيون مع الفحوصات المرجعية. الرسائل داخل التطبيق تفرّق بين «اشتباه» و«حالة تحتاج مراجعة» و«حالة تميل للسليمة».",
        ),
        (
            "مين المفروض يستخدمها؟",
            "الأطباء ومقدمو الرعاية الصحية في سياق الفرز والمراجعة. هي ليست أداة تشخيص ذاتي للأفراد، لأن قراءة النتيجة تحتاج سياقًا إكلينيكيًا: العمر، والتاريخ العائلي، والسكري، وضغط العين، وفحص القرص البصري.",
        ),
        (
            "إيه نوع الصورة المطلوبة؟",
            "صورة قاع عين بصيغة JPG أو PNG. الأفضل صورة مباشرة واضحة، بتركيز جيد وإضاءة متوازنة، بدون انعكاسات قوية على العدسة. الصور المأخوذة من شاشة أو من صورة مطبوعة تقلّل دقة التقييم.",
        ),
        (
            "إيه معنى النسب الثلاثة المعروضة؟",
            "النسبة الأولى هي حصة احتمال الجلوكوما، والثانية حصة الحالة السليمة، والثالثة مؤشر «عدم الحسم / مراجعة أو أسباب أخرى». المؤشر الثالث يرتفع كلما اقترب الاحتمال الخام من المنتصف، أي كلما كانت الحالة أقل حسمًا، وهذا مقصود حتى لا تُقرأ الحالة الحدّية كقرار قاطع.",
        ),
        (
            "إيه معنى العتبة 0.42؟",
            "إذا كان الاحتمال الخام أكبر من أو يساوي 0.42، تُصنَّف الحالة كاشتباه جلوكوما وتظهر رسالة تنبيه. العتبة لم تُؤخذ 0.5 افتراضيًا، بل اعتُمدت من مرحلة التحقق لتوازن بين تفويت الحالات والتنبيهات الكاذبة في سياق الفرز.",
        ),
        (
            "ليه النتيجة طلعت «مراجعة» بدل «سليم» أو «مريض»؟",
            "لأن الاحتمال الخام كان قريبًا من المنتصف، فرفع المنطق وزن عدم الحسم. هذه ليست رسالة خطأ، بل إشارة إلى أن الصورة أو الحالة لا تسمح بقرار واضح آليًا، وأن المراجعة المتخصصة هي الخطوة الصحيحة.",
        ),
        (
            "هل تُغني عن OCT أو مجال الرؤية أو قياس ضغط العين؟",
            "لا، ولا تُستخدم بديلًا عنها. المنصة تعمل على صورة قاع العين فقط، بينما تأكيد التشخيص ومتابعته يعتمدان على OCT ومجال الرؤية وضغط العين وفحص زاوية العين. دور المنصة هو تقصير المسافة إلى هذه الفحوصات، لا استبدالها.",
        ),
        (
            "الصور بتتخزن أو بتتبعت لحد؟",
            "الصور تُعالَج داخل جلسة التشغيل نفسها، ولا تُرسل إلى خدمة خارجية، ولا تُكتب إلى قاعدة بيانات في هذا الإصدار. أي استخدام بحثي لاحق للصور يحتاج موافقة مستنيرة وإخفاء هوية مسبق.",
        ),
        (
            "ينفع أستخدمها على الموبايل أو التابلت؟",
            "نعم، الواجهة مبنية على Streamlit ومتجاوبة مع أحجام الشاشات المختلفة. لكن دقة الصورة الملتقطة بكاميرا الهاتف، لا حجم الشاشة، هي ما يحدد جودة التقييم.",
        ),
        (
            "إيه أداء النموذج بالأرقام؟",
            "لم تُنشر أرقام دقة (Accuracy / Sensitivity / Specificity) لهذا الإصدار. ما هو موثّق هو نتائج تجارب تشغيلية على عدد محدود من الصور، وهي ليست مقاييس دقة. التحقق على مجموعة اختبار مستقلة وأكبر مرحلة قادمة في خريطة الطريق.",
        ),
    ]

    for _q, _a in _faq:
        with st.expander(_q):
            st.write(_a)

    st.markdown(
        "<div class='ov-wrap'><div class='ov-note'>لو سؤالك مش موجود هنا، أو لاحظت حاجة في النتيجة مش واضحة، اكتبها في تقرير المشروع، والأسئلة المتكررة بتتضاف للصفحة دي.</div></div>",
        unsafe_allow_html=True,
    )
# التنقل والواجهة
# -------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "splash"

if st.session_state.page == "splash":
    st.markdown("<br>", unsafe_allow_html=True)
    render_centered_square_logo(size_px=240)
    st.markdown("<h1 class='med-blue-heading' style='margin-top: 6px;'>OrosVision AI</h1>", unsafe_allow_html=True)
    st.markdown("<h3 class='med-blue-heading'>رُؤيةٌ تَستَبِقُ الظَّلام</h3>", unsafe_allow_html=True)
    st.markdown("<p class='med-blue-sub'>منصة الذكاء الاصطناعي التفسيري للفحص المبكر للجلوكوما</p>", unsafe_allow_html=True)

    _, col2, _ = st.columns([1.2, 1, 1.2])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("الدخول إلى المنصة الطبية", use_container_width=True):
            st.session_state.page = "intake"
            st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if st.button("تعرّف على المشروع أولًا", use_container_width=True, key="ov_splash_about"):
            st.session_state.page = "home"
            st.rerun()
        st.markdown("<p style='text-align:center;font-size:12.5px;color:#93a8b8;margin-top:10px;'>نسخة أولية للعرض والبحث، وليست تشخيصًا طبيًا.</p>", unsafe_allow_html=True)
    st.stop()

render_centered_square_logo(size_px=135)
st.markdown("<h2 class='med-blue-heading' style='margin-bottom: 2px;'>OrosVision AI: Clinical Intelligence Platform</h2>", unsafe_allow_html=True)
st.markdown("<p class='med-blue-sub' style='font-size: 16px; margin-bottom: 16px;'>رُؤيةٌ تَستَبِقُ الظَّلام</p>", unsafe_allow_html=True)

_ov_active = st.session_state.page
st.markdown(
    "<style>.st-key-ov_nav_" + _ov_active + " button {"
    "background: transparent !important;"
    "border-bottom-color: rgba(79, 179, 224, 0.9) !important;"
    "color: #ffffff !important;"
    "box-shadow: inset 0 -1px 0 rgba(79, 179, 224, 0.9) !important;"
    "}</style>",
    unsafe_allow_html=True,
)
_ov_cols = st.columns(6)
for _ov_col, (_ov_key, _ov_label) in zip(_ov_cols, OV_NAV_PAGES):
    with _ov_col:
        if st.button(_ov_label, key="ov_nav_" + _ov_key, use_container_width=True):
            st.session_state.page = _ov_key

nav1, nav2, nav3, nav4 = st.columns(4)
with nav1:
    if st.button("١ـ بيانات المريض 📝", use_container_width=True):
        st.session_state.page = "intake"
with nav2:
    if st.button("٢ـ الفحص الذكي (AI)", use_container_width=True):
        st.session_state.page = "screening"
with nav3:
    if st.button("٣ـ المتابعة الزمنية 📈", use_container_width=True):
        st.session_state.page = "temporal"
with nav4:
    if st.button("٤ـ التوعية الطبية 🔅", use_container_width=True):
        st.session_state.page = "awareness"

st.markdown("---")

if st.session_state.page == "intake":
    st.header("التسجيل الإكلينيكي للمريض")
    with st.form("patient_intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            p_name = st.text_input("اسم المريض / كود الملف *")
            p_age = st.number_input("العمر *", min_value=1, max_value=120, value=45)
        with col2:
            p_gender = st.selectbox("الجنس", ["ذكر", "أنثى"])
            p_phone = st.text_input("رقم للتواصل / ملاحظات")

        st.markdown("### التاريخ المرضي وعوامل الخطورة")
        c1, c2, c3 = st.columns(3)
        with c1:
            has_diabetes = st.checkbox("مرض السكري (Diabetes)")
        with c2:
            has_hypertension = st.checkbox("ارتفاع ضغط الدم (Hypertension)")
        with c3:
            has_family = st.checkbox("تاريخ عائلي للإصابة بالجلوكوما")

        eye_notes = st.text_area("الأدوية الحالية أو ملاحظات إكلينيكية (مثل: إنسولين، قطرات ضغط العين)")

        if st.form_submit_button("حفظ والانتقال للفحص"):
            if not p_name.strip():
                st.error("يرجى إدخال اسم المريض أو كود الملف أولاً.")
            else:
                st.session_state["patient_name"] = p_name.strip()
                st.session_state["has_diabetes"] = has_diabetes
                st.session_state["has_hypertension"] = has_hypertension
                st.session_state["has_family"] = has_family
                st.session_state["eye_notes"] = eye_notes.strip()
                st.session_state["intake_complete"] = True
                st.success("تم حفظ البيانات بنجاح.")
                time.sleep(0.5)
                st.session_state.page = "screening"
                st.rerun()

elif st.session_state.page == "screening":
    st.header("الفحص اللحظي لقاع العين والتحليل التفسيري (Grad-CAM)")

    if not st.session_state.get("intake_complete", False):
        st.warning("يرجى إدخال بيانات المريض أولاً في صفحة التسجيل.")
        if st.button("الانتقال لصفحة التسجيل"):
            st.session_state.page = "intake"
            st.rerun()
    else:
        p_name = st.session_state.get("patient_name", "غير محدد")
        has_dia = st.session_state.get("has_diabetes", False)
        has_hyp = st.session_state.get("has_hypertension", False)
        has_fam = st.session_state.get("has_family", False)
        notes = st.session_state.get("eye_notes", "")

        risk_factors = []
        if has_dia or "سكري" in notes.lower() or "إنسولين" in notes.lower() or "انسولين" in notes.lower():
            risk_factors.append("السكري / أدوية السكري")
        if has_hyp:
            risk_factors.append("ارتفاع ضغط الدم")
        if has_fam:
            risk_factors.append("تاريخ عائلي للجلوكوما")

        st.markdown(
            f"**المريض:** {p_name} | **عوامل الخطورة المسجلة:** "
            f"{'، '.join(risk_factors) if risk_factors else 'لا يوجد عوامل خطورة مسجلة'}"
        )

        use_auto_crop = st.checkbox("قص تلقائي لمنطقة قاع العين (استبعاد الكشاف والأطراف تلقائياً)", value=True)
        uploaded_file = st.file_uploader("ارفع صورة قاع العين (Fundus Image)", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            raw_img = Image.open(uploaded_file).convert("RGB")
            try:
                with st.spinner("جاري القص التلقائي وتطبيق CLAHE وتشغيل ResNet18 وتوليد Grad-CAM..."):
                    out = run_real_inference(raw_img, threshold=THRESHOLD, use_auto_crop=use_auto_crop)

                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.subheader("منطقة قاع العين المقصوصة")
                    st.image(out["cropped_img"], use_container_width=True)
                with col_b:
                    st.subheader("الصورة بعد تحسين الإضاءة (CLAHE)")
                    st.image(out["clahe_img"], use_container_width=True)
                with col_c:
                    st.subheader("خريطة التركيز البصري (Grad-CAM)")
                    st.image(out["overlay_img"], use_container_width=True)

                st.markdown("---")
                m1, m2, m3 = st.columns(3)
                m1.metric("احتمالية جلوكوما (Glaucoma)", f"{out['glaucoma_pct']:.1f}%")
                m2.metric("احتمالية سليم (Normal)", f"{out['normal_pct']:.1f}%")
                m3.metric("احتمالية عدم حسم / مراجعة أو أسباب أخرى", f"{out['other_pct']:.1f}%")

                st.caption(
                    f"العتبة المعتمدة من Validation: {THRESHOLD:.2f} | "
                    f"احتمال الموديل الخام قبل التوزيع: {out['prob']:.4f}"
                )

                if out["pred_label"] == 1:
                    st.error(
                        "تنبيه فحص مبدئي: نتيجة الموديل تتجاوز العتبة المعتمدة (0.42) وتشير لاشتباه جلوكوما. "
                        "يُنصح بمراجعة طبيب عيون مختص."
                    )
                elif out["other_pct"] >= 25.0:
                    st.warning(
                        "نتيجة غير حاسمة / تحتاج مراجعة: النسبتان متقاربتان نسبياً، مما يرفع مؤشر المراجعة "
                        "أو احتمالية وجود تغيرات أو أسباب بصرية أخرى تستدعي فحصاً متخصصاً."
                    )
                else:
                    st.success(
                        "نتيجة فحص مبدئي: المؤشر يميل بوضوح نحو الحالة السليمة مع ضرورة المتابعة الدورية."
                    )

                if risk_factors:
                    st.info(
                        "ملاحظة من الملف الإكلينيكي: تم تسجيل ("
                        + "، ".join(risk_factors)
                        + "). يُنصح بأخذ هذه العوامل في الاعتبار عند المتابعة الطبية."
                    )

            except FileNotFoundError:
                st.error(
                    f"لم يتم العثور على ملف الأوزان: `{WEIGHTS_PATH}`. "
                    "ارفعي `best_glaucoma_clahe_finetuned.pth` بجانب `app.py`."
                )

elif st.session_state.page == "temporal":
    st.header("المتابعة الزمنية (مقارنة صورتين)")
    col_old, col_new = st.columns(2)
    with col_old:
        old_file = st.file_uploader("صورة فحص سابقة", type=["jpg", "jpeg", "png"], key="temp_old")
        if old_file:
            st.image(apply_clahe_rgb(auto_crop_fundus_region(Image.open(old_file))), caption="الفحص السابق (مقصوص + CLAHE)", use_container_width=True)
    with col_new:
        new_file = st.file_uploader("صورة فحص أحدث", type=["jpg", "jpeg", "png"], key="temp_new")
        if new_file:
            st.image(apply_clahe_rgb(auto_crop_fundus_region(Image.open(new_file))), caption="الفحص الأحدث (مقصوص + CLAHE)", use_container_width=True)

elif st.session_state.page == "awareness":
    st.markdown("""
        <div class="med-card">
            <h2 style="color: #1e3a8a; margin-top:0;">💌 رسالة أمل ونبض إنساني | Medical Awareness & Heart</h2>
            <p style="font-size: 19px !important; color: #1d4ed8; font-weight: 700 !important; line-height: 1.8; margin-bottom: 20px;">
                "النور هو أغلى ما يمتلكه الإنسان لرؤية أحبابه وجمال هذا العالم.. والجلوكوما تُعرف بـ (اللص الصامت للبصر) لأنها تسرق النور تدريجياً وبدون ألم."
            </p>
            <p style="font-size: 17px !important; color: #1e3a8a; line-height: 1.8;">
                لأننا نؤمن أن كل عين تستحق أن تستمر في رؤية النور، ولأن الكشف المبكر يحمي أكثر من <b>90%</b> من المرضى من فقدان البصر الدائم (وفقًا لتقديرات منظمة الصحة العالمية)، وُلدت منصة <b>OrosVision AI</b>.. لكي نكون درعًا وقائيًا يحمي العيون قبل أن يمتد إليها الظلام.
            </p>
            <div style="margin-top: 25px; padding: 20px; background: rgba(239, 246, 255, 0.95); border-radius: 18px; border-right: 5px solid #1d4ed8;">
                <p style="margin: 0 0 10px 0; color: #1d4ed8; font-weight: 700; line-height: 1.8;">
                    الضوء ينسل بلا صخب، واليقظة المبكرة تقيم السد بوجه العتمة. هذا الموقع عين ساهرة ترصد الخلل قبل أن يطال البصر 🔆.
                </p>
                <p style="margin: 0; color: #1d4ed8; font-weight: 700; line-height: 1.8;">
                    Light fades without a sound, and only early vigilance stands against the dark. This platform is a watchful eye, intercepting the unseen before it claims your sight 🔆.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

# =====================================================================
# [إضافة] توجيه صفحات الموقع التعريفية + الفوتر
# كتلة مستقلة تمامًا عن سلسلة if/elif الأصلية، ولا تتقاطع معها لأن
# مفاتيح الصفحات مختلفة.
# =====================================================================
if st.session_state.page == "home":
    ov_page_home()
elif st.session_state.page == "glaucoma":
    ov_page_glaucoma()
elif st.session_state.page == "how":
    ov_page_how()
elif st.session_state.page == "project":
    ov_page_project()
elif st.session_state.page == "research":
    ov_page_research()
elif st.session_state.page == "faq":
    ov_page_faq()

ov_footer()