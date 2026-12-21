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
# [إضافة] طبقة تصميم الصفحات التعريفية
# ملاحظة: لم يتم تعديل أي قاعدة CSS من قواعدك الأصلية.
# كل القواعد هنا جديدة وبأسماء تبدأ بـ ov- ولا تلمس الصفحات التشغيلية.
# =====================================================================

st.markdown("""
<style>
    .ov-wrap {
        direction: rtl;
        text-align: right;
        font-family: 'IBM Plex Sans Arabic', 'Plus Jakarta Sans', sans-serif;
        color: #1f2937;
        max-width: 1060px;
        margin: 0 auto;
    }

    .ov-hero {
        position: relative;
        overflow: hidden;
        border: 1px solid #bfdbfe;
        border-radius: 26px;
        padding: 42px 38px 36px 38px;
        background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 52%, #e0f2fe 100%);
        margin: 8px 0 24px 0;
    }

    .ov-hero::after {
        content: "";
        position: absolute;
        left: -70px;
        top: -80px;
        width: 260px;
        height: 260px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(37, 99, 235, 0.16), rgba(37, 99, 235, 0) 70%);
        pointer-events: none;
    }

    .ov-eyebrow {
        display: inline-block;
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif;
        font-size: 12.5px;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #1d4ed8;
        background: #ffffff;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 6px 15px;
        margin-bottom: 18px;
    }

    .ov-h1 {
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif;
        font-size: 43px;
        line-height: 1.2;
        font-weight: 800;
        color: #1e3a8a;
        margin: 0 0 12px 0;
    }

    .ov-lead {
        font-size: 18px;
        line-height: 1.95;
        color: #1e293b;
        max-width: 780px;
        margin: 0;
    }

    .ov-hero-note {
        font-size: 13.5px;
        line-height: 1.8;
        color: #475569;
        margin: 16px 0 0 0;
        padding-top: 14px;
        border-top: 1px dashed #bfdbfe;
    }

    .ov-stats {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 13px;
        margin: 0 0 8px 0;
    }

    .ov-stat {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 18px;
        padding: 18px 16px 15px 16px;
        box-shadow: 0 6px 18px rgba(30, 58, 138, 0.05);
    }

    .ov-stat b {
        display: block;
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif;
        font-size: 27px;
        font-weight: 800;
        color: #1d4ed8;
        line-height: 1.15;
        text-align: right;
    }

    .ov-stat span {
        display: block;
        font-size: 13.5px;
        line-height: 1.65;
        color: #334155;
        margin-top: 7px;
    }

    .ov-stat i {
        display: block;
        font-style: normal;
        font-size: 11.5px;
        line-height: 1.6;
        color: #64748b;
        margin-top: 9px;
        padding-top: 8px;
        border-top: 1px solid #eff6ff;
    }

    .ov-sec {
        margin: 36px 0 0 0;
    }

    .ov-kicker {
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: #2563eb;
        margin-bottom: 7px;
    }

    .ov-h2 {
        font-size: 26px;
        font-weight: 800;
        color: #1e3a8a;
        line-height: 1.35;
        margin: 0 0 12px 0;
    }

    .ov-h3 {
        font-size: 18px;
        font-weight: 700;
        color: #1e3a8a;
        line-height: 1.5;
        margin: 0 0 8px 0;
    }

    .ov-p {
        font-size: 16px;
        line-height: 1.95;
        color: #1f2937;
        margin: 0 0 12px 0;
    }

    .ov-p:last-child {
        margin-bottom: 0;
    }

    .ov-muted {
        font-size: 13.5px;
        line-height: 1.8;
        color: #64748b;
    }

    .ov-grid-2 {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 14px;
    }

    .ov-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
    }

    .ov-card {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 18px;
        padding: 20px 19px;
        box-shadow: 0 6px 18px rgba(30, 58, 138, 0.04);
    }

    .ov-card h4 {
        font-size: 16.5px;
        font-weight: 700;
        color: #1e3a8a;
        margin: 0 0 8px 0;
        line-height: 1.5;
    }

    .ov-card p {
        font-size: 14.5px;
        line-height: 1.85;
        color: #334155;
        margin: 0;
    }

    .ov-card .ov-idx {
        display: inline-block;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 12px;
        font-weight: 800;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 2px 9px;
        margin-bottom: 10px;
    }

    .ov-steps {
        display: grid;
        grid-template-columns: 1fr;
        gap: 10px;
        margin-top: 4px;
    }

    .ov-step {
        display: grid;
        grid-template-columns: 46px 1fr;
        gap: 14px;
        align-items: start;
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 16px;
        padding: 16px 18px;
    }

    .ov-step-n {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1d4ed8;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 17px;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .ov-step h4 {
        font-size: 16px;
        font-weight: 700;
        color: #1e3a8a;
        margin: 2px 0 6px 0;
    }

    .ov-step p {
        font-size: 14.5px;
        line-height: 1.85;
        color: #334155;
        margin: 0;
    }

    .ov-step code,
    .ov-code {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 13px;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 1px 6px;
        color: #0f172a;
        direction: ltr;
        display: inline-block;
    }

    .ov-rows {
        border: 1px solid #dbeafe;
        border-radius: 18px;
        overflow: hidden;
        background: #ffffff;
    }

    .ov-row {
        display: grid;
        grid-template-columns: 210px 1fr;
        gap: 16px;
        padding: 14px 18px;
        border-bottom: 1px solid #eff6ff;
    }

    .ov-row:last-child {
        border-bottom: none;
    }

    .ov-row-l {
        font-size: 14.5px;
        font-weight: 700;
        color: #1e3a8a;
        line-height: 1.7;
    }

    .ov-row-r {
        font-size: 14.5px;
        line-height: 1.85;
        color: #334155;
    }

    .ov-quote {
        border-right: 5px solid #1d4ed8;
        background: rgba(239, 246, 255, 0.85);
        border-radius: 16px;
        padding: 20px 22px;
        margin: 0;
    }

    .ov-quote p {
        font-size: 17px;
        line-height: 1.9;
        font-weight: 700;
        color: #1d4ed8;
        margin: 0 0 8px 0;
    }

    .ov-quote span {
        font-size: 13px;
        color: #475569;
    }

    .ov-note {
        background: #f8fafc;
        border: 1px dashed #bfdbfe;
        border-radius: 14px;
        padding: 14px 17px;
        font-size: 13.5px;
        line-height: 1.85;
        color: #475569;
        margin-top: 14px;
    }

    .ov-alert {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-right: 5px solid #dc2626;
        border-radius: 14px;
        padding: 16px 18px;
        margin-top: 14px;
    }

    .ov-alert b {
        display: block;
        color: #b91c1c;
        font-size: 15px;
        margin-bottom: 6px;
    }

    .ov-alert p {
        font-size: 14px;
        line-height: 1.85;
        color: #7f1d1d;
        margin: 0;
    }

    .ov-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
    }

    .ov-tag {
        font-size: 12.5px;
        font-weight: 600;
        color: #1d4ed8;
        background: #ffffff;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 5px 13px;
    }

    .ov-bullets {
        margin: 0;
        padding: 0 18px 0 0;
        list-style: none;
    }

    .ov-bullets li {
        position: relative;
        font-size: 15px;
        line-height: 1.9;
        color: #334155;
        margin-bottom: 7px;
        padding-right: 18px;
    }

    .ov-bullets li::before {
        content: "";
        position: absolute;
        right: 0;
        top: 12px;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #2563eb;
    }

    .ov-refs {
        font-size: 13.5px;
        line-height: 1.9;
        color: #475569;
        direction: ltr;
        text-align: left;
    }

    .ov-refs li {
        margin-bottom: 8px;
    }

    .ov-foot {
        direction: rtl;
        text-align: right;
        font-family: 'IBM Plex Sans Arabic', 'Plus Jakarta Sans', sans-serif;
        max-width: 1060px;
        margin: 44px auto 8px auto;
        padding-top: 20px;
        border-top: 1px solid #e2e8f0;
    }

    .ov-foot-top {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        align-items: baseline;
        justify-content: space-between;
    }

    .ov-foot-brand {
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', sans-serif;
        font-size: 15px;
        font-weight: 800;
        color: #1e3a8a;
    }

    .ov-foot-brand span {
        font-family: 'IBM Plex Sans Arabic', sans-serif;
        font-weight: 600;
        font-size: 13.5px;
        color: #2563eb;
        margin-right: 8px;
    }

    .ov-foot-note {
        font-size: 12.5px;
        line-height: 1.8;
        color: #64748b;
        margin-top: 10px;
    }

    .ov-foot-legal {
        font-size: 12px;
        color: #94a3b8;
        margin-top: 6px;
        direction: ltr;
        text-align: right;
    }

    @media (max-width: 900px) {
        [class*="st-key-ov_nav_"] button {
            min-height: 34px !important;
            padding: 2px 6px !important;
            font-size: 12.5px !important;
        }
        .ov-stats {
            grid-template-columns: 1fr 1fr;
        }
        .ov-grid-2,
        .ov-grid-3 {
            grid-template-columns: 1fr;
        }
        .ov-row {
            grid-template-columns: 1fr;
            gap: 4px;
        }
        .ov-h1 {
            font-size: 31px;
        }
        .ov-hero {
            padding: 28px 20px 24px 20px;
        }
        .ov-h2 {
            font-size: 22px;
        }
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
<div class="ov-hero">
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
<div class="ov-hero">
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
<div class="ov-hero">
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
<div class="ov-hero">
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
<div class="ov-hero">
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
<div class="ov-hero">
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
        st.markdown("<p style='text-align:center;font-size:12.5px;color:#64748b;margin-top:10px;'>نسخة أولية للعرض والبحث، وليست تشخيصًا طبيًا.</p>", unsafe_allow_html=True)
    st.stop()

render_centered_square_logo(size_px=135)
st.markdown("<h2 class='med-blue-heading' style='margin-bottom: 2px;'>OrosVision AI: Clinical Intelligence Platform</h2>", unsafe_allow_html=True)
st.markdown("<p class='med-blue-sub' style='font-size: 16px; margin-bottom: 16px;'>رُؤيةٌ تَستَبِقُ الظَّلام</p>", unsafe_allow_html=True)

_ov_active = st.session_state.page
st.markdown(
    "<style>.st-key-ov_nav_" + _ov_active + " button {"
    "background: #1d4ed8 !important;"
    "border-color: #1d4ed8 !important;"
    "color: #ffffff !important;"
    "box-shadow: 0 6px 16px rgba(29, 78, 216, 0.22) !important;"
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