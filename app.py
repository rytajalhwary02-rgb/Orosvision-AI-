import random
import time
import cv2
import matplotlib.pyplot as plt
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
    page_icon="🕯️",
    layout="wide"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.42
WEIGHTS_PATH = "best_glaucoma_clahe_finetuned.pth"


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
# وحدة الفحص التفاعلي لمجال الرؤية (Visual Field Screening)
# -------------------------------------------------------------
VF_DIRECTIONS = [
    ("شرق (يمين)", 0, (0.92, 0.50)),
    ("شمال شرق", 45, (0.83, 0.17)),
    ("شمال (أعلى)", 90, (0.50, 0.08)),
    ("شمال غرب", 135, (0.17, 0.17)),
    ("غرب (يسار)", 180, (0.08, 0.50)),
    ("جنوب غرب", 225, (0.17, 0.83)),
    ("جنوب (أسفل)", 270, (0.50, 0.92)),
    ("جنوب شرق", 315, (0.83, 0.83)),
]


def init_vf_state(mode: str = "محيطي (Peripheral)"):
    dirs = VF_DIRECTIONS.copy()
    if mode == "مركزي (Central)":
        dirs = [
            ("شرق قريب", 0, (0.70, 0.50)),
            ("شمال قريب", 90, (0.50, 0.28)),
            ("غرب قريب", 180, (0.30, 0.50)),
            ("جنوب قريب", 270, (0.50, 0.72)),
            ("شمال شرق قريب", 45, (0.64, 0.34)),
            ("شمال غرب قريب", 135, (0.36, 0.34)),
        ]
    random.shuffle(dirs)
    st.session_state["vf_queue"] = dirs
    st.session_state["vf_results"] = []
    st.session_state["vf_active"] = True
    st.session_state["vf_stim_start"] = time.time()


def render_vf_arena(stim_label: str, pos: tuple[float, float], dot_px: int, arena_h_px: int, target_dist_cm: int):
    x_pct = pos[0] * 100.0
    y_pct = pos[1] * 100.0
    arena_html = f"""
    <div style="
        position: relative;
        width: 100%;
        height: {arena_h_px}px;
        background: radial-gradient(circle at center, #162436 0%, #0b121c 100%);
        border: 2px solid #2b4563;
        border-radius: 16px;
        overflow: hidden;
        margin: 10px 0 14px 0;
    ">
        <div style="
            position: absolute;
            top: 10px;
            left: 14px;
            background: rgba(15, 23, 42, 0.78);
            color: #e2e8f0;
            padding: 5px 10px;
            border-radius: 8px;
            font-size: 12px;
            border: 1px solid #334155;
        ">📱 قرّب الشاشة لمسافة قريبة نحو <b>{target_dist_cm} سم</b> تقريباً</div>
        <div style="
            position: absolute;
            left: 50%;
            top: 50%;
            transform: translate(-50%, -50%);
            color: #ffffff;
            font-size: 32px;
            font-weight: bold;
            user-select: none;
            text-shadow: 0 0 10px rgba(255,255,255,0.55);
        ">+</div>
        <div style="
            position: absolute;
            left: {x_pct:.1f}%;
            top: {y_pct:.1f}%;
            transform: translate(-50%, -50%);
            width: {dot_px}px;
            height: {dot_px}px;
            background-color: #38bdf8;
            border-radius: 50%;
            box-shadow: 0 0 16px #38bdf8;
        " title="{stim_label}"></div>
        <div style="
            position: absolute;
            bottom: 10px;
            right: 14px;
            color: #cbd5e1;
            font-size: 12px;
        ">قرّب الشاشة نحو {target_dist_cm} سم وثبّت نظرك على علامة (+) في المنتصف دون تحريك العين نحو النقطة</div>
    </div>
    """
    st.markdown(arena_html, unsafe_allow_html=True)


def build_vf_polar_chart(results: list[dict]):
    labels = [r["label"] for r in results]
    angles_deg = [r["angle"] for r in results]
    angles_rad = [np.deg2rad(a) for a in angles_deg]
    radii = [1.0 if r["seen"] else 0.35 for r in results]
    colors = ["#22c55e" if r["seen"] else "#ef4444" for r in results]

    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(111, polar=True)
    ax.scatter(angles_rad, radii, c=colors, s=180, edgecolors="white", linewidth=1.2, zorder=3)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0.35, 1.0])
    ax.set_yticklabels(["غير مرئي", "مرئي"], fontsize=8)
    ax.set_thetagrids(angles_deg, labels, fontsize=8)
    ax.set_title("خريطة استجابة مجال الرؤية (Visual Field Map)", pad=16, fontsize=11)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------
# التنقل والواجهة
# -------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "splash"

if st.session_state.page == "splash":
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center; color: #0d3b66;'>👁️ OrosVision AI</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #2e6930;'>رُؤيةٌ تَستَبِقُ الظَّلام</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #555;'>منصة الذكاء الاصطناعي التفسيري للفحص المبكر للجلوكوما</p>", unsafe_allow_html=True)

    _, col2, _ = st.columns([1, 1, 1])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⚕️ الدخول إلى المنصة الطبية", use_container_width=True):
            st.session_state.page = "intake"
            st.rerun()
    st.stop()

st.title("🕯️ OrosVision AI: Clinical Intelligence Platform")
nav1, nav2, nav3, nav4, nav5 = st.columns(5)
with nav1:
    if st.button("١ـ بيانَات المريض 📝", use_container_width=True):
        st.session_state.page = "intake"
with nav2:
    if st.button("٢ـ الفحص الذّكي (AI) 🔍", use_container_width=True):
        st.session_state.page = "screening"
with nav3:
    if st.button("٣ـ المُتابعة الزمنِية 📈", use_container_width=True):
        st.session_state.page = "temporal"
with nav4:
    if st.button("٤ـ التوعِية الطبية 🔅", use_container_width=True):
        st.session_state.page = "awareness"
with nav5:
    if st.button("٥ـ مجال الرؤية 👁️‍🗨️", use_container_width=True):
        st.session_state.page = "visual_field"

st.markdown("---")

if st.session_state.page == "intake":
    st.header("📝 التسجيل الإكلينيكي للمريض")
    with st.form("patient_intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            p_name = st.text_input("اسم المريض / كود الملف *")
            p_age = st.number_input("العمر *", min_value=1, max_value=120, value=45)
        with col2:
            p_gender = st.selectbox("الجنس", ["ذكر", "أنثى"])
            p_phone = st.text_input("رقم للتواصل / ملاحظات")

        st.markdown("### 🧬 التاريخ المرضي وعوامل الخطورة:")
        c1, c2, c3 = st.columns(3)
        with c1:
            has_diabetes = st.checkbox("مرض السكري (Diabetes)")
        with c2:
            has_hypertension = st.checkbox("ارتفاع ضغط الدم (Hypertension)")
        with c3:
            has_family = st.checkbox("تاريخ عائلي للإصابة بالجلوكوما")

        eye_notes = st.text_area("الأدوية الحالية أو ملاحظات إكلينيكية (مثل: إنسولين، قطرات ضغط العين...)")

        if st.form_submit_button("حفظ والانتقال للفحص ➡️"):
            if not p_name.strip():
                st.error("❌ يرجى إدخال اسم المريض أو كود الملف أولاً.")
            else:
                st.session_state["patient_name"] = p_name.strip()
                st.session_state["has_diabetes"] = has_diabetes
                st.session_state["has_hypertension"] = has_hypertension
                st.session_state["has_family"] = has_family
                st.session_state["eye_notes"] = eye_notes.strip()
                st.session_state["intake_complete"] = True
                st.success("✅ تم حفظ البيانات بنجاح.")
                time.sleep(0.5)
                st.session_state.page = "screening"
                st.rerun()

elif st.session_state.page == "screening":
    st.header("🔍 الفحص اللحظي لقاع العين والتحليل التفسيري (Grad-CAM)")

    if not st.session_state.get("intake_complete", False):
        st.warning("⚠️ يرجى إدخال بيانات المريض أولاً في صفحة التسجيل.")
        if st.button("الانتقال لصفحة التسجيل ⬅️"):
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

        use_auto_crop = st.checkbox("✂️ قص تلقائي لمنطقة قاع العين (استبعاد الكشاف والأطراف تلقائياً)", value=True)
        uploaded_file = st.file_uploader("ارفع صورة قاع العين (Fundus Image)...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            raw_img = Image.open(uploaded_file).convert("RGB")
            try:
                with st.spinner("جاري القص التلقائي وتطبيق CLAHE وتشغيل ResNet18 وتوليد Grad-CAM..."):
                    out = run_real_inference(raw_img, threshold=THRESHOLD, use_auto_crop=use_auto_crop)

                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.subheader("✂️ منطقة قاع العين المقصوصة")
                    st.image(out["cropped_img"], use_container_width=True)
                with col_b:
                    st.subheader("📷 الصورة بعد تحسين الإضاءة (CLAHE)")
                    st.image(out["clahe_img"], use_container_width=True)
                with col_c:
                    st.subheader("🧠 خريطة التركيز البصري (Grad-CAM)")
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
                        "⚠️ **تنبيه فحص مبدئي:** نتيجة الموديل تتجاوز العتبة المعتمدة (0.42) وتشير لاشتباه جلوكوما. "
                        "يُنصح بمراجعة طبيب عيون مختص."
                    )
                elif out["other_pct"] >= 25.0:
                    st.warning(
                        "⚠️ **نتيجة غير حاسمة / تحتاج مراجعة:** النسبتان متقاربتان نسبياً، مما يرفع مؤشر المراجعة "
                        "أو احتمالية وجود تغيرات/أسباب بصرية أخرى تستدعي فحصاً متخصصاً."
                    )
                else:
                    st.success(
                        "✅ **نتيجة فحص مبدئي:** المؤشر يميل بوضوح نحو الحالة السليمة مع ضرورة المتابعة الدورية."
                    )

                if risk_factors:
                    st.info(
                        "📌 **ملاحظة من الملف الإكلينيكي:** تم تسجيل ("
                        + "، ".join(risk_factors)
                        + "). يُنصح بأخذ هذه العوامل في الاعتبار عند المتابعة الطبية."
                    )

            except FileNotFoundError:
                st.error(
                    f"❌ لم يتم العثور على ملف الأوزان: `{WEIGHTS_PATH}`. "
                    "ارفعي `best_glaucoma_clahe_finetuned.pth` بجانب `app.py`."
                )

elif st.session_state.page == "temporal":
    st.header("📈 المتابعة الزمنية (مقارنة صورتين)")
    col_old, col_new = st.columns(2)
    with col_old:
        old_file = st.file_uploader("صورة فحص سابقة", type=["jpg", "jpeg", "png"], key="temp_old")
        if old_file:
            st.image(apply_clahe_rgb(auto_crop_fundus_region(Image.open(old_file))), caption="الفحص السابق (مقصوص + CLAHE)", use_container_width=True)
    with col_new:
        new_file = st.file_uploader("صورة فحص أحدث", type=["jpg", "jpeg", "png"], key="temp_new")
        if new_file:
            st.image(apply_clahe_rgb(auto_crop_fundus_region(Image.open(new_file))), caption="الفحص الأحدث (مقصوص + CLAHE)", use_container_width=True)

elif st.session_state.page == "visual_field":
    st.header("👁️‍🗨️ تحديد وفحص مجال الرؤية التفاعلي (Visual Field)")
    st.caption(
        "اختبار مبدئي استرشادي لتقييم الاستجابة البصرية في الاتجاهات المختلفة أثناء تثبيت النظر على المركز. "
        "لا يُعد بديلاً عن جهاز فحص مجال الرؤية الطبي (Perimeter)."
    )

    p_name = st.session_state.get("patient_name", "غير محدد")
    st.markdown(f"**الملف النشط:** {p_name}")

    st.info(
        "📱 **إرشاد القُرب والوضعية:** قرّب/ي الشاشة من عينك لمسافة قريبة ومريحة نحو **15 سم** تقريباً (أو **20 سم** في الفحص المركزي) "
        "بحيث لا تسبب زغللة أو إجهاداً للعين، مع تثبيت النظر على علامة **`+`** في المنتصف طوال المحطات."
    )

    cfg1, cfg2, cfg3, cfg4 = st.columns(4)
    with cfg1:
        vf_mode = st.selectbox("نطاق الفحص", ["محيطي (Peripheral)", "مركزي (Central)"])
    with cfg2:
        dot_px = st.slider("حجم النقطة الضوئية (px)", min_value=10, max_value=28, value=16, step=2)
    with cfg3:
        arena_h_px = st.slider("ارتفاع شاشة التفاعل (px)", min_value=420, max_value=680, value=500, step=20)
    with cfg4:
        tested_eye = st.selectbox("العين المفحوصة", ["العين اليمنى (OD)", "العين اليسرى (OS)", "كلتا العينين"])

    target_dist_cm = 15 if vf_mode == "محيطي (Peripheral)" else 20

    if st.button("▶️ بدء / إعادة ضبط الاختبار التفاعلي", use_container_width=True):
        init_vf_state(vf_mode)
        st.rerun()

    queue = st.session_state.get("vf_queue", [])
    results = st.session_state.get("vf_results", [])
    vf_active = st.session_state.get("vf_active", False)

    if vf_active and len(queue) > 0:
        current_label, current_angle, current_pos = queue[0]
        total_steps = len(queue) + len(results)
        current_step = len(results) + 1

        st.progress(len(results) / max(total_steps, 1))
        st.markdown(
            f"**المحطة {current_step} من {total_steps}** — "
            f"قرّب الشاشة نحو **{target_dist_cm} سم**، وحدّد هل لاحظت النقطة دون تحريك نظرك عن (`+`)"
        )

        render_vf_arena(current_label, current_pos, dot_px, arena_h_px, target_dist_cm)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("👁️ رأيت النقطة", use_container_width=True):
                rt = time.time() - st.session_state.get("vf_stim_start", time.time())
                results.append({
                    "label": current_label,
                    "angle": current_angle,
                    "seen": True,
                    "rt_sec": round(rt, 2),
                })
                st.session_state["vf_results"] = results
                st.session_state["vf_queue"] = queue[1:]
                st.session_state["vf_stim_start"] = time.time()
                st.rerun()
        with b2:
            if st.button("🙈 لم أرها / غير واضحة", use_container_width=True):
                rt = time.time() - st.session_state.get("vf_stim_start", time.time())
                results.append({
                    "label": current_label,
                    "angle": current_angle,
                    "seen": False,
                    "rt_sec": round(rt, 2),
                })
                st.session_state["vf_results"] = results
                st.session_state["vf_queue"] = queue[1:]
                st.session_state["vf_stim_start"] = time.time()
                st.rerun()

    elif len(results) > 0:
        st.session_state["vf_active"] = False
        seen_count = sum(1 for r in results if r["seen"])
        detection_pct = (seen_count / len(results)) * 100.0
        seen_rts = [r["rt_sec"] for r in results if r["seen"]]
        avg_rt = (sum(seen_rts) / len(seen_rts)) if seen_rts else 0.0
        missed_dirs = [r["label"] for r in results if not r["seen"]]

        st.session_state["vf_summary"] = {
            "eye": tested_eye,
            "mode": vf_mode,
            "recommended_dist_cm": target_dist_cm,
            "detection_pct": detection_pct,
            "avg_rt": avg_rt,
            "missed_dirs": missed_dirs,
        }

        m1, m2, m3 = st.columns(3)
        m1.metric("نسبة رصد النقاط", f"{detection_pct:.1f}%")
        m2.metric("متوسط زمن الاستجابة", f"{avg_rt:.2f} ثانية")
        m3.metric("اتجاهات لم تُرصد", f"{len(missed_dirs)} / {len(results)}")

        c_chart, c_table = st.columns([1, 1])
        with c_chart:
            fig = build_vf_polar_chart(results)
            st.pyplot(fig)
            plt.close(fig)
        with c_table:
            st.subheader("📋 تفاصيل الاستجابة حسب الاتجاه")
            st.dataframe(
                [
                    {
                        "الاتجاه": r["label"],
                        "النتيجة": "مرئي ✅" if r["seen"] else "غير مرئي ⚠️",
                        "زمن الاستجابة (ث)": r["rt_sec"],
                    }
                    for r in results
                ],
                use_container_width=True,
                hide_index=True,
            )

        if len(missed_dirs) == 0:
            st.success("✅ استجابة شاملة في جميع الاتجاهات المختبرة خلال هذه الجلسة الاسترشادية.")
        else:
            st.warning(
                "⚠️ لوحظ عدم رصد أو تأخر في الاتجاهات التالية: ("
                + "، ".join(missed_dirs)
                + "). يُنصح بإعادة الفحص في إضاءة غرفة مناسبة أو مراجعة طبيب عيون لإجراء فحص مجال رؤية قياسي."
            )
    else:
        st.info("اضغطي على **بدء / إعادة ضبط الاختبار التفاعلي** لبدء جلسة فحص مجال الرؤية.")

elif st.session_state.page == "awareness":
    st.header("📚 التوعية الطبية حول الجلوكوما")
    st.markdown("""
    * **الجلوكوما (المياه الزرقاء):** تؤثر على العصب البصري وغالباً ترتبط بارتفاع ضغط العين، وقد تتطور دون أعراض واضحة في البداية.
    * **أهمية الفحص المبكر:** الكشف المبكر والمتابعة المنتظمة يساعدان في الحفاظ على الرؤية.
    * **التفسير البصري (`Grad-CAM`):** يوضح المناطق التي ركّز عليها النموذج لدعم شفافية الفحص.
    * **مجال الرؤية (Visual Field):** متابعة الاستجابة الطرفية والمركزية تساعد في رصد أي نقص مبكر في الرؤية بجانب فحص قاع العين.
    """)
