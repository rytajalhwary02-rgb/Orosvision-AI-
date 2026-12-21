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
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@200;300;400;500;600;700&display=swap');

:root{
    --ov-bg-0:#02080c; --ov-bg-1:#04121a;
    --ov-ink:#f0f6f5; --ov-ink-2:#b7cbca; --ov-ink-3:#7f9698;
    --ov-line:rgba(190,228,228,.15); --ov-line-2:rgba(190,228,228,.07);
    --ov-warm:#ff7a3d; --ov-warm-2:#ffa878; --ov-cool:#a8dcec;
    --ov-teal:#5fe0da; --ov-teal-2:#9ff0ea; --ov-mist:#eaf3f2;
    --ov-font-ar:'IBM Plex Sans Arabic','Plus Jakarta Sans',sans-serif;
    --ov-font-en:'Plus Jakarta Sans','IBM Plex Sans Arabic',sans-serif;
}

html, body, .stApp{
    background-color: var(--ov-bg-0) !important;
    color: var(--ov-ink-2);
}

.stApp{
    background-image:
        radial-gradient(900px 520px at 84% -10%, rgba(95,224,218,.10), transparent 62%),
        radial-gradient(1000px 640px at 8% 2%, rgba(126,198,232,.07), transparent 66%),
        radial-gradient(1200px 900px at 52% 118%, rgba(10,116,124,.22), transparent 72%),
        linear-gradient(180deg,#04121a 0%, #030b12 45%, #02080c 100%) !important;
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
    border-color: rgba(95,224,218,.6) !important;
    background: rgba(95,224,218,.07) !important;
    color: #ffffff !important;
    box-shadow: 0 0 0 1px rgba(95,224,218,.12), 0 10px 26px rgba(0,0,0,.45) !important;
}
.stButton > button:focus:not(:active){ border-color: rgba(95,224,218,.7) !important; }
[data-testid="stFormSubmitButton"] button{
    background: linear-gradient(100deg,#5fe0da,#9ff0ea) !important;
    border: none !important; color: #04222a !important;
    font-weight: 700 !important; border-radius: 3px !important;
    box-shadow: 0 12px 34px rgba(95,224,218,.20) !important;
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
    border-color: rgba(95,224,218,.62) !important; box-shadow: 0 0 0 1px rgba(95,224,218,.16) !important;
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
[role="option"]:hover, [role="option"][data-focused="true"]{ background:rgba(95,224,218,.14) !important; color:#fff !important; }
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
    background:#4fd6d0 !important; border:1px solid #4fd6d0 !important;
}
[data-testid="stCheckbox"] label:has(input:checked) > div:nth-of-type(1) svg{ fill:#04222a !important; }
[data-testid="stExpander"]{
    border:1px solid rgba(198,220,238,.13) !important;
    border-radius:3px !important;
    background: rgba(255,255,255,.015) !important;
    margin-bottom:10px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{ color:#e8f1f9 !important; }
[data-testid="stExpander"] summary:hover{ background: rgba(95,224,218,.06) !important; }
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
        radial-gradient(62% 96% at 88% -6%, rgba(95,224,218,.17), transparent 62%),
        radial-gradient(74% 120% at 26% -20%, rgba(160,208,240,.12), transparent 64%),
        linear-gradient(158deg, #061620 0%, #04121a 52%, #020a10 100%);
    box-shadow: 0 40px 90px rgba(0,0,0,.6), inset 0 1px 0 rgba(210,235,255,.06);
}
.ov-hero::after{
    content:""; position:absolute; top:0; right:0; left:0; height:1px;
    background: linear-gradient(90deg, transparent 4%, rgba(95,224,218,.7) 28%, rgba(234,243,242,.3) 62%, transparent 96%);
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
    color: #cfe4e3;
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
    color: #6fe3de !important; margin-bottom: 12px;
}
.ov-kicker::after{
    content:""; width:64px; height:1px;
    background: repeating-linear-gradient(90deg, rgba(150,240,235,.5) 0 1px, transparent 1px 4px);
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
    background: linear-gradient(270deg, rgba(95,224,218,.08), rgba(95,224,218,0) 68%);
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
.med-card p[style*="19px"]{ color:#b9f2ef !important; }
.med-card p[style*="17px"]{ color:#c3d4e1 !important; }
.med-card div[style*="rgba(239, 246, 255"]{
    background: linear-gradient(120deg, rgba(95,224,218,.10), rgba(234,243,242,.05)) !important;
    border-right: 3px solid var(--ov-teal) !important;
    border-radius: 3px !important;
}
.med-card div[style*="rgba(239, 246, 255"] p{ color:#d8f7f4 !important; }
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
    border-bottom-color: rgba(95,224,218,.6) !important; box-shadow:none !important;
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
        radial-gradient(560px 380px at 50% 2%, rgba(95,224,218,.16), rgba(95,224,218,0) 72%),
        radial-gradient(900px 900px at 50% 34%, rgba(234,243,242,.07), rgba(234,243,242,0) 70%),
        radial-gradient(1200px 800px at 50% 108%, rgba(10,116,124,.22), rgba(10,116,124,0) 74%);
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
    box-shadow: 0 18px 46px rgba(95,224,218,.20) !important;
}
.stApp:has(h1.med-blue-heading) [data-testid="stButton"] button:hover{
    box-shadow: 0 22px 60px rgba(95,224,218,.30) !important;
    filter: brightness(1.03);
}
.stApp:has(h1.med-blue-heading) [class*="st-key-ov_splash_about"] button{
    background: transparent !important;
    border: 1px solid rgba(198,220,238,.26) !important;
    color: #dbe8f2 !important;
    box-shadow: none !important;
}
.stApp:has(h1.med-blue-heading) [class*="st-key-ov_splash_about"] button:hover{
    border-color: rgba(95,224,218,.6) !important; color:#fff !important;
    background: rgba(95,224,218,.07) !important;
}
[class*="st-key-ov_home_cta_intake"] button{
    background: linear-gradient(100deg,#f6faf9,#dceceb) !important;
    border: none !important; color: #04222a !important; font-weight: 600 !important;
    box-shadow: 0 16px 40px rgba(95,224,218,.18) !important;
}
[class*="st-key-ov_home_cta_intake"] button:hover{ filter: brightness(1.03); box-shadow: 0 20px 54px rgba(95,224,218,.28) !important; }
/* ================= lens motif: engraved contour lines ================= */
:root{ --ov-lens: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA4MDAgODAwIj48ZGVmcz48cmFkaWFsR3JhZGllbnQgaWQ9ImMiIGN4PSI1MCUiIGN5PSI1MCUiIHI9IjUwJSI+PHN0b3Agb2Zmc2V0PSIwIiBzdG9wLWNvbG9yPSIjZmZmIiBzdG9wLW9wYWNpdHk9Ii45NSIvPjxzdG9wIG9mZnNldD0iLjM4IiBzdG9wLWNvbG9yPSIjZGZmOGZhIiBzdG9wLW9wYWNpdHk9Ii40MiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2JmZWVmMiIgc3RvcC1vcGFjaXR5PSIwIi8+PC9yYWRpYWxHcmFkaWVudD48L2RlZnM+PGcgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZDlmNGY3IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MDAsNDAwKSI+PGNpcmNsZSByPSIxNCIgc3Ryb2tlLW9wYWNpdHk9IjAuMzQiIHN0cm9rZS13aWR0aD0iMS4zIi8+PGNpcmNsZSByPSIyMiIgc3Ryb2tlLW9wYWNpdHk9IjAuMzMiIHN0cm9rZS13aWR0aD0iMS4zIi8+PGNpcmNsZSByPSIyOSIgc3Ryb2tlLW9wYWNpdHk9IjAuMzIiIHN0cm9rZS13aWR0aD0iMS4zIi8+PGNpcmNsZSByPSIzNyIgc3Ryb2tlLW9wYWNpdHk9IjAuMzIiIHN0cm9rZS13aWR0aD0iMS4zIiBzdHJva2UtZGFzaGFycmF5PSIxLjUgNyIvPjxjaXJjbGUgcj0iNDQiIHN0cm9rZS1vcGFjaXR5PSIwLjMxIiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iNTIiIHN0cm9rZS1vcGFjaXR5PSIwLjMwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWRhc2hhcnJheT0iNiAxMCIvPjxjaXJjbGUgcj0iNjAiIHN0cm9rZS1vcGFjaXR5PSIwLjI5IiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iNjciIHN0cm9rZS1vcGFjaXR5PSIwLjI4IiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iNzUiIHN0cm9rZS1vcGFjaXR5PSIwLjI4IiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iODIiIHN0cm9rZS1vcGFjaXR5PSIwLjI3IiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iOTAiIHN0cm9rZS1vcGFjaXR5PSIwLjI2IiBzdHJva2Utd2lkdGg9IjEuMiIvPjxjaXJjbGUgcj0iOTgiIHN0cm9rZS1vcGFjaXR5PSIwLjI1IiBzdHJva2Utd2lkdGg9IjEuMSIvPjxjaXJjbGUgcj0iMTA1IiBzdHJva2Utb3BhY2l0eT0iMC4yNSIgc3Ryb2tlLXdpZHRoPSIxLjEiIHN0cm9rZS1kYXNoYXJyYXk9IjEuNSA3Ii8+PGNpcmNsZSByPSIxMTMiIHN0cm9rZS1vcGFjaXR5PSIwLjI0IiBzdHJva2Utd2lkdGg9IjEuMSIvPjxjaXJjbGUgcj0iMTIwIiBzdHJva2Utb3BhY2l0eT0iMC4yMyIgc3Ryb2tlLXdpZHRoPSIxLjEiLz48Y2lyY2xlIHI9IjEyOCIgc3Ryb2tlLW9wYWNpdHk9IjAuMjIiIHN0cm9rZS13aWR0aD0iMS4xIi8+PGNpcmNsZSByPSIxMzYiIHN0cm9rZS1vcGFjaXR5PSIwLjIyIiBzdHJva2Utd2lkdGg9IjEuMSIvPjxjaXJjbGUgcj0iMTQzIiBzdHJva2Utb3BhY2l0eT0iMC4yMSIgc3Ryb2tlLXdpZHRoPSIxLjEiLz48Y2lyY2xlIHI9IjE1MSIgc3Ryb2tlLW9wYWNpdHk9IjAuMjAiIHN0cm9rZS13aWR0aD0iMS4wIiBzdHJva2UtZGFzaGFycmF5PSI2IDEwIi8+PGNpcmNsZSByPSIxNTgiIHN0cm9rZS1vcGFjaXR5PSIwLjIwIiBzdHJva2Utd2lkdGg9IjEuMCIvPjxjaXJjbGUgcj0iMTY2IiBzdHJva2Utb3BhY2l0eT0iMC4xOSIgc3Ryb2tlLXdpZHRoPSIxLjAiLz48Y2lyY2xlIHI9IjE3NCIgc3Ryb2tlLW9wYWNpdHk9IjAuMTgiIHN0cm9rZS13aWR0aD0iMS4wIiBzdHJva2UtZGFzaGFycmF5PSIxLjUgNyIvPjxjaXJjbGUgcj0iMTgxIiBzdHJva2Utb3BhY2l0eT0iMC4xOCIgc3Ryb2tlLXdpZHRoPSIxLjAiLz48Y2lyY2xlIHI9IjE4OSIgc3Ryb2tlLW9wYWNpdHk9IjAuMTciIHN0cm9rZS13aWR0aD0iMS4wIi8+PGNpcmNsZSByPSIxOTYiIHN0cm9rZS1vcGFjaXR5PSIwLjE2IiBzdHJva2Utd2lkdGg9IjEuMCIvPjxjaXJjbGUgcj0iMjA0IiBzdHJva2Utb3BhY2l0eT0iMC4xNiIgc3Ryb2tlLXdpZHRoPSIwLjkiLz48Y2lyY2xlIHI9IjIxMiIgc3Ryb2tlLW9wYWNpdHk9IjAuMTUiIHN0cm9rZS13aWR0aD0iMC45Ii8+PGNpcmNsZSByPSIyMjIiIHN0cm9rZS1vcGFjaXR5PSIwLjE0IiBzdHJva2Utd2lkdGg9IjAuOSIvPjxjaXJjbGUgcj0iMjMyIiBzdHJva2Utb3BhY2l0eT0iMC4xMyIgc3Ryb2tlLXdpZHRoPSIwLjkiLz48Y2lyY2xlIHI9IjI0MyIgc3Ryb2tlLW9wYWNpdHk9IjAuMTIiIHN0cm9rZS13aWR0aD0iMC45Ii8+PGNpcmNsZSByPSIyNTMiIHN0cm9rZS1vcGFjaXR5PSIwLjEyIiBzdHJva2Utd2lkdGg9IjAuOSIgc3Ryb2tlLWRhc2hhcnJheT0iMS41IDciLz48Y2lyY2xlIHI9IjI2NCIgc3Ryb2tlLW9wYWNpdHk9IjAuMTEiIHN0cm9rZS13aWR0aD0iMC44IiBzdHJva2UtZGFzaGFycmF5PSI2IDEwIi8+PGNpcmNsZSByPSIyNzQiIHN0cm9rZS1vcGFjaXR5PSIwLjEwIiBzdHJva2Utd2lkdGg9IjAuOCIvPjxjaXJjbGUgcj0iMjg0IiBzdHJva2Utb3BhY2l0eT0iMC4wOSIgc3Ryb2tlLXdpZHRoPSIwLjgiLz48Y2lyY2xlIHI9IjI5NSIgc3Ryb2tlLW9wYWNpdHk9IjAuMDkiIHN0cm9rZS13aWR0aD0iMC44Ii8+PGNpcmNsZSByPSIzMDUiIHN0cm9rZS1vcGFjaXR5PSIwLjA4IiBzdHJva2Utd2lkdGg9IjAuOCIvPjxjaXJjbGUgcj0iMzE2IiBzdHJva2Utb3BhY2l0eT0iMC4wNyIgc3Ryb2tlLXdpZHRoPSIwLjciLz48Y2lyY2xlIHI9IjMyNiIgc3Ryb2tlLW9wYWNpdHk9IjAuMDciIHN0cm9rZS13aWR0aD0iMC43Ii8+PGNpcmNsZSByPSIzMzYiIHN0cm9rZS1vcGFjaXR5PSIwLjA2IiBzdHJva2Utd2lkdGg9IjAuNyIvPjxjaXJjbGUgcj0iMzQ3IiBzdHJva2Utb3BhY2l0eT0iMC4wNiIgc3Ryb2tlLXdpZHRoPSIwLjciIHN0cm9rZS1kYXNoYXJyYXk9IjEuNSA3Ii8+PGNpcmNsZSByPSIzNTciIHN0cm9rZS1vcGFjaXR5PSIwLjA1IiBzdHJva2Utd2lkdGg9IjAuNyIvPjxjaXJjbGUgcj0iMzY4IiBzdHJva2Utb3BhY2l0eT0iMC4wNSIgc3Ryb2tlLXdpZHRoPSIwLjYiLz48Y2lyY2xlIHI9IjM3OCIgc3Ryb2tlLW9wYWNpdHk9IjAuMDQiIHN0cm9rZS13aWR0aD0iMC42Ii8+PGNpcmNsZSByPSIzODgiIHN0cm9rZS1vcGFjaXR5PSIwLjA0IiBzdHJva2Utd2lkdGg9IjAuNiIvPjwvZz48ZyBmaWxsPSIjZWFmY2ZmIiBmaWxsLW9wYWNpdHk9Ii4yMiI+PGNpcmNsZSBjeD0iNDU1IiBjeT0iNDc5IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NDYiIGN5PSI0ODUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQzNSIgY3k9IjQ4OSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDI1IiBjeT0iNDkzIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0MTQiIGN5PSI0OTUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQwMyIgY3k9IjQ5NiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzkyIiBjeT0iNDk2IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzODEiIGN5PSI0OTQiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM3MCIgY3k9IjQ5MSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzU5IiBjeT0iNDg3IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNTAiIGN5PSI0ODIiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM0MCIgY3k9IjQ3NSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzMyIiBjeT0iNDY4IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMjUiIGN5PSI0NjAiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMxOCIgY3k9IjQ1MCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzEzIiBjeT0iNDQxIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMDkiIGN5PSI0MzAiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMwNiIgY3k9IjQxOSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzA0IiBjeT0iNDA4IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMDQiIGN5PSIzOTciIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMwNSIgY3k9IjM4NiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzA3IiBjeT0iMzc1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMTEiIGN5PSIzNjUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMxNiIgY3k9IjM1NCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzIxIiBjeT0iMzQ1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzMjgiIGN5PSIzMzYiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjMzNiIgY3k9IjMyOCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzQ1IiBjeT0iMzIxIiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzNTQiIGN5PSIzMTUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM2NSIgY3k9IjMxMSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzc1IiBjeT0iMzA3IiByPSIxLjMiLz48Y2lyY2xlIGN4PSIzODYiIGN5PSIzMDUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjM5NyIgY3k9IjMwNCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDA4IiBjeT0iMzA0IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0MTkiIGN5PSIzMDYiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQzMCIgY3k9IjMwOSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDQxIiBjeT0iMzEzIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NTAiIGN5PSIzMTgiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ2MCIgY3k9IjMyNSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDY4IiBjeT0iMzMyIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NzUiIGN5PSIzNDAiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ4MiIgY3k9IjM1MCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDg3IiBjeT0iMzU5IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0OTEiIGN5PSIzNzAiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ5NCIgY3k9IjM4MSIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDk2IiBjeT0iMzkyIiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0OTYiIGN5PSI0MDMiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ5NSIgY3k9IjQxNCIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDkzIiBjeT0iNDI1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0ODkiIGN5PSI0MzUiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ4NCIgY3k9IjQ0NiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iNDc5IiBjeT0iNDU1IiByPSIxLjMiLz48Y2lyY2xlIGN4PSI0NzIiIGN5PSI0NjQiIHI9IjEuMyIvPjxjaXJjbGUgY3g9IjQ2NCIgY3k9IjQ3MiIgcj0iMS4zIi8+PGNpcmNsZSBjeD0iMzU1IiBjeT0iNTc2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNDEiIGN5PSI1NzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMyNyIgY3k9IjU2NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzE0IiBjeT0iNTYxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMDIiIGN5PSI1NTMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI5MCIgY3k9IjU0NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjc4IiBjeT0iNTM1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNjgiIGN5PSI1MjUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI1OCIgY3k9IjUxNCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjQ5IiBjeT0iNTAyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNDIiIGN5PSI0OTAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIzNSIgY3k9IjQ3NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjI5IiBjeT0iNDYzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMjUiIGN5PSI0NDkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIyMSIgY3k9IjQzNSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjE5IiBjeT0iNDIxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMTgiIGN5PSI0MDYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIxOCIgY3k9IjM5MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjE5IiBjeT0iMzc3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMjIiIGN5PSIzNjIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIyNiIgY3k9IjM0OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjMwIiBjeT0iMzM0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMzYiIGN5PSIzMjEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI0MyIgY3k9IjMwOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjUxIiBjeT0iMjk1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNjAiIGN5PSIyODQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI3MCIgY3k9IjI3MyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjgwIiBjeT0iMjYzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyOTIiIGN5PSIyNTQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMwNCIgY3k9IjI0NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzE3IiBjeT0iMjM4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMzAiIGN5PSIyMzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM0NCIgY3k9IjIyNyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzU4IiBjeT0iMjIzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNzIiIGN5PSIyMjAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM4NyIgY3k9IjIxOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDAxIiBjeT0iMjE4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MTYiIGN5PSIyMTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQzMSIgY3k9IjIyMSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDQ1IiBjeT0iMjI0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NTkiIGN5PSIyMjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ3MyIgY3k9IjIzMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDg2IiBjeT0iMjM5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0OTgiIGN5PSIyNDciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUxMCIgY3k9IjI1NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTIyIiBjeT0iMjY1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MzIiIGN5PSIyNzUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU0MiIgY3k9IjI4NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTUxIiBjeT0iMjk4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NTgiIGN5PSIzMTAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU2NSIgY3k9IjMyMyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTcxIiBjeT0iMzM3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NzUiIGN5PSIzNTEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU3OSIgY3k9IjM2NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTgxIiBjeT0iMzc5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1ODIiIGN5PSIzOTQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU4MiIgY3k9IjQwOSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTgxIiBjeT0iNDIzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NzgiIGN5PSI0MzgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU3NCIgY3k9IjQ1MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTcwIiBjeT0iNDY2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NjQiIGN5PSI0NzkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU1NyIgY3k9IjQ5MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTQ5IiBjeT0iNTA1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NDAiIGN5PSI1MTYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUzMCIgY3k9IjUyNyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTIwIiBjeT0iNTM3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MDgiIGN5PSI1NDYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ5NiIgY3k9IjU1NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDgzIiBjeT0iNTYyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NzAiIGN5PSI1NjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ1NiIgY3k9IjU3MyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDQyIiBjeT0iNTc3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MjgiIGN5PSI1ODAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQxMyIgY3k9IjU4MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzk5IiBjeT0iNTgyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzODQiIGN5PSI1ODEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM2OSIgY3k9IjU3OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTUyIiBjeT0iNTExIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNDYiIGN5PSI0OTYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE0MCIgY3k9IjQ4MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTM2IiBjeT0iNDY1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMzIiIGN5PSI0NDkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEzMCIgY3k9IjQzMiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTI4IiBjeT0iNDE2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMjgiIGN5PSI0MDAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEyOSIgY3k9IjM4MyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTMwIiBjeT0iMzY3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxMzMiIGN5PSIzNTEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjEzNiIgY3k9IjMzNSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTQwIiBjeT0iMzE5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNDYiIGN5PSIzMDMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE1MiIgY3k9IjI4OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTU5IiBjeT0iMjczIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNjciIGN5PSIyNTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE3NiIgY3k9IjI0NSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTg2IiBjeT0iMjMyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxOTciIGN5PSIyMTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIwOCIgY3k9IjIwNyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjIwIiBjeT0iMTk2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMzMiIGN5PSIxODYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI0NiIgY3k9IjE3NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjYwIiBjeT0iMTY3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNzQiIGN5PSIxNTkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI4OSIgY3k9IjE1MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzA0IiBjeT0iMTQ2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMTkiIGN5PSIxNDAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMzNSIgY3k9IjEzNiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzUxIiBjeT0iMTMyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNjgiIGN5PSIxMzAiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM4NCIgY3k9IjEyOCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDAwIiBjeT0iMTI4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MTciIGN5PSIxMjkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQzMyIgY3k9IjEzMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDQ5IiBjeT0iMTMzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NjUiIGN5PSIxMzYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ4MSIgY3k9IjE0MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDk3IiBjeT0iMTQ2IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1MTIiIGN5PSIxNTIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUyNyIgY3k9IjE1OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTQxIiBjeT0iMTY3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NTUiIGN5PSIxNzYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU2OCIgY3k9IjE4NiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTgxIiBjeT0iMTk3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1OTMiIGN5PSIyMDgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYwNCIgY3k9IjIyMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjE0IiBjeT0iMjMzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2MjQiIGN5PSIyNDYiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYzMyIgY3k9IjI2MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjQxIiBjeT0iMjc0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NDgiIGN5PSIyODkiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY1NCIgY3k9IjMwNCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjYwIiBjeT0iMzE5IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NjQiIGN5PSIzMzUiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY2OCIgY3k9IjM1MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjcwIiBjeT0iMzY4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NzIiIGN5PSIzODQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY3MiIgY3k9IjQwMCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjcxIiBjeT0iNDE3IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NzAiIGN5PSI0MzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY2NyIgY3k9IjQ0OSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjY0IiBjeT0iNDY1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NjAiIGN5PSI0ODEiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjY1NCIgY3k9IjQ5NyIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjQ4IiBjeT0iNTEyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2NDEiIGN5PSI1MjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYzMyIgY3k9IjU0MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNjI0IiBjeT0iNTU1IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI2MTQiIGN5PSI1NjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjYwMyIgY3k9IjU4MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTkyIiBjeT0iNTkzIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1ODAiIGN5PSI2MDQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjU2NyIgY3k9IjYxNCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTU0IiBjeT0iNjI0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI1NDAiIGN5PSI2MzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjUyNiIgY3k9IjY0MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNTExIiBjeT0iNjQ4IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0OTYiIGN5PSI2NTQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQ4MSIgY3k9IjY2MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDY1IiBjeT0iNjY0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0NDkiIGN5PSI2NjgiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjQzMiIgY3k9IjY3MCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iNDE2IiBjeT0iNjcyIiByPSIwLjkiLz48Y2lyY2xlIGN4PSI0MDAiIGN5PSI2NzIiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjM4MyIgY3k9IjY3MSIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzY3IiBjeT0iNjcwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzNTEiIGN5PSI2NjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjMzNSIgY3k9IjY2NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMzE5IiBjeT0iNjYwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIzMDMiIGN5PSI2NTQiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI4OCIgY3k9IjY0OCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjczIiBjeT0iNjQxIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyNTkiIGN5PSI2MzMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjI0NSIgY3k9IjYyNCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMjMyIiBjeT0iNjE0IiByPSIwLjkiLz48Y2lyY2xlIGN4PSIyMTkiIGN5PSI2MDMiIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjIwNyIgY3k9IjU5MiIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTk2IiBjeT0iNTgwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxODYiIGN5PSI1NjciIHI9IjAuOSIvPjxjaXJjbGUgY3g9IjE3NiIgY3k9IjU1NCIgcj0iMC45Ii8+PGNpcmNsZSBjeD0iMTY3IiBjeT0iNTQwIiByPSIwLjkiLz48Y2lyY2xlIGN4PSIxNTkiIGN5PSI1MjYiIHI9IjAuOSIvPjwvZz48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNlYWZjZmYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDQwMCw0MDApIj48Y2lyY2xlIHI9IjMwMCIgc3Ryb2tlLXdpZHRoPSIxLjEiIHN0cm9rZS1vcGFjaXR5PSIuMTIiIHN0cm9rZS1kYXNoYXJyYXk9IjM0IDE2IDggMjIiLz48Y2lyY2xlIHI9IjMzNCIgc3Ryb2tlLXdpZHRoPSIuOSIgc3Ryb2tlLW9wYWNpdHk9Ii4wOSIgc3Ryb2tlLWRhc2hhcnJheT0iMjAgMjggNiAxNCIvPjxjaXJjbGUgcj0iMzY4IiBzdHJva2Utd2lkdGg9Ii44IiBzdHJva2Utb3BhY2l0eT0iLjA2IiBzdHJva2UtZGFzaGFycmF5PSI0NCAyMiIvPjwvZz48ZyB0cmFuc2Zvcm09InRyYW5zbGF0ZSg0MDAsNDAwKSI+PGNpcmNsZSByPSIxMzAiIGZpbGw9InVybCgjYykiLz48Y2lyY2xlIHI9IjgiIGZpbGw9IiNmZmYiIGZpbGwtb3BhY2l0eT0iLjg1Ii8+PC9nPjwvc3ZnPg=="); }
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
        0 0 12px 2px rgba(190,250,250,.5),
        -140px 46px 0 -.6px rgba(255,255,255,.85),
        -300px -34px 0 -.7px rgba(210,250,250,.7),
        74px 150px 0 -.7px rgba(255,255,255,.6),
        -60px 208px 0 -.8px rgba(190,250,250,.55),
        210px 62px 0 -.8px rgba(255,255,255,.45);
}
.ov-hero::before{
    content:""; position:absolute; left:-120px; bottom:-190px; width:520px; height:420px;
    background: radial-gradient(52% 52% at 50% 50%, rgba(10,140,146,.30), rgba(10,140,146,0) 70%);
    filter: blur(26px); pointer-events:none;
}

/* quiet repeating element in section dividers */
.ov-sec{ position:relative; }
.ov-sec::before{
    content:""; position:absolute; right:0; left:0; top:-26px; height:1px;
    background: repeating-linear-gradient(90deg, rgba(150,240,235,.34) 0 1px, transparent 1px 6px);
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
        radial-gradient(560px 380px at 50% 2%, rgba(95,224,218,.16), rgba(95,224,218,0) 72%),
        radial-gradient(900px 900px at 50% 34%, rgba(234,243,242,.07), rgba(234,243,242,0) 70%),
        radial-gradient(1200px 800px at 50% 106%, rgba(10,116,124,.24), rgba(10,116,124,0) 74%);
    background-repeat: no-repeat;
    background-size: 1120px 1120px, auto, auto, auto;
    background-position: center 76px, center top, center top, center bottom;
}
h1.med-blue-heading{ text-shadow: 0 0 90px rgba(150,240,238,.30), 0 0 30px rgba(0,0,0,.55); }

@media (max-width: 900px){
    .stApp:has(h1.med-blue-heading) [data-testid="stMainBlockContainer"]{
        background-size: 720px 720px, auto, auto, auto;
        background-position: center 196px, center top, center top, center bottom;
    }
    .ov-sec::after{ width:200px; height:200px; left:-76px; top:-100px; }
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
        st.markdown("<p style='text-align:center;font-size:12.5px;color:#8ea6a6;margin-top:10px;'>نسخة أولية للعرض والبحث، وليست تشخيصًا طبيًا.</p>", unsafe_allow_html=True)
    st.stop()

render_centered_square_logo(size_px=135)
st.markdown("<h2 class='med-blue-heading' style='margin-bottom: 2px;'>OrosVision AI: Clinical Intelligence Platform</h2>", unsafe_allow_html=True)
st.markdown("<p class='med-blue-sub' style='font-size: 16px; margin-bottom: 16px;'>رُؤيةٌ تَستَبِقُ الظَّلام</p>", unsafe_allow_html=True)

_ov_active = st.session_state.page
st.markdown(
    "<style>.st-key-ov_nav_" + _ov_active + " button {"
    "background: transparent !important;"
    "border-bottom-color: rgba(95, 224, 218, 0.9) !important;"
    "color: #ffffff !important;"
    "box-shadow: inset 0 -1px 0 rgba(95, 224, 218, 0.9) !important;"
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