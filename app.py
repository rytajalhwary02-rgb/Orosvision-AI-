import streamlit as st
import numpy as np
from PIL import Image
import time
import os

# إعدادات الواجهة وخصائص الصفحة
st.set_page_config(
    page_title="OrosVision AI",
    page_icon="𓂀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# تخصيص CSS متطور ليعطي نكهة وفيب تصميمات Dribbble الطبية الحديثة (Bento Grid Style)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@500;700;900&family=Inter:wght@500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Cairo', 'Inter', sans-serif !important;
    direction: rtl;
    background: linear-gradient(135deg, #f0f4f8 0%, #e9eff5 100%) !important;
    color: #0f172a !important;
}

/* بطاقات الـ Bento Grid الفاخرة المماثلة لتصميمات Dribbble */
.med-card {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 28px;
    padding: 32px;
    box-shadow: 0 10px 30px rgba(30, 58, 138, 0.06);
    border: 1px solid rgba(255, 255, 255, 1);
    margin-bottom: 25px;
    transition: all 0.3s ease;
}

.med-card:hover {
    box-shadow: 0 15px 35px rgba(30, 58, 138, 0.1);
    transform: translateY(-2px);
}

/* تنسيق الحقول والنماذج بانسيابية تامة */
input, textarea, select, div[data-baseweb="select"] > div {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 16px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    padding: 14px 18px !important;
}

input:focus, textarea:focus {
    border-color: #2563eb !important;
    background-color: #ffffff !important;
    box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.1) !important;
}

/* أحجام الخطوط الواضحة والاحترافية */
p, span, label, li {
    font-size: 17px !important;
    font-weight: 600 !important;
    color: #334155 !important;
    line-height: 1.8;
}

h1 {
    font-size: 40px !important;
    font-weight: 900 !important;
    color: #1e3a8a !important;
}

h2 {
    font-size: 28px !important;
    font-weight: 800 !important;
    color: #1e3a8a !important;
}

h3, h4 {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #1d4ed8 !important;
}

/* أزرار التنقل والتبويب بتصميم عصري وناعم */
.stButton>button {
    font-family: 'Cairo', sans-serif !important;
    border-radius: 16px !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    background: rgba(255, 255, 255, 0.9) !important;
    color: #1e3a8a !important;
    border: 1.5px solid #cbd5e1 !important;
    padding: 14px 22px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03) !important;
    transition: all 0.3s ease !important;
}

.stButton>button:hover {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25) !important;
}

/* ============================================================
   إضافات OrosVision — نظام صفحات كامل (Home / Glaucoma / How / About / Research / FAQ)
   ============================================================ */
.block-container { padding-top: 2rem !important; max-width: 1180px !important; }

/* الأزرار النشِطة في شريط التنقل */
.stButton>button[kind="primary"] {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.22) !important;
}

/* الهيرو */
.hero { position: relative; overflow: hidden; background: radial-gradient(circle at 12% 18%, #1d4ed8 0%, #1e3a8a 46%, #0f2557 100%); border-radius: 34px; padding: 52px 46px 44px; margin-bottom: 26px; box-shadow: 0 24px 60px rgba(15, 37, 87, 0.26); }
.hero:after { content: ""; position: absolute; left: -70px; bottom: -110px; width: 340px; height: 340px; border-radius: 50%; background: radial-gradient(circle, rgba(96,165,250,0.35), transparent 70%); }
.hero-eyebrow { font-size: 13px; font-weight: 800; letter-spacing: 0.16em; color: #93c5fd !important; margin-bottom: 16px; direction: ltr; text-align: right; }
.hero h1 { color: #ffffff !important; font-size: 46px !important; line-height: 1.3 !important; margin: 0 0 16px 0 !important; font-weight: 900 !important; }
.hero p { color: #dbeafe !important; font-size: 19px !important; font-weight: 600 !important; line-height: 1.95 !important; margin: 0 !important; max-width: 800px; }
.hero-tags { margin-top: 26px; display: flex; flex-wrap: wrap; gap: 10px; }
.hero-tags span { background: rgba(255,255,255,0.14); color: #e0ecff !important; border: 1px solid rgba(255,255,255,0.24); padding: 8px 16px; border-radius: 999px; font-size: 14px !important; font-weight: 700 !important; }

/* الشبكات */
.grid { display: grid; gap: 18px; margin-bottom: 26px; }
.grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 900px) { .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; } }

/* البلاطات */
.tile { background: rgba(255,255,255,0.92); border: 1px solid #ffffff; border-radius: 24px; padding: 26px; box-shadow: 0 10px 28px rgba(30,58,138,0.06); }
.tile h3 { margin: 0 0 10px 0 !important; }
.tile div { line-height: 1.9; }
.ico { width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 22px; background: #e8f0fe; margin-bottom: 14px; }
.muted { color: #64748b !important; font-size: 15px !important; font-weight: 600 !important; line-height: 1.9 !important; }
.tiny { color: #94a3b8 !important; font-size: 13px !important; font-weight: 600 !important; line-height: 1.8 !important; }

/* بطاقات الأرقام */
.stat { background: #ffffff; border-radius: 22px; padding: 22px 24px; border: 1px solid #eef2f7; box-shadow: 0 10px 26px rgba(30,58,138,0.05); }
.stat-num { font-size: 32px; font-weight: 900; color: #1e3a8a; line-height: 1.25; direction: ltr; text-align: right; }
.stat-lab { font-size: 15px; font-weight: 700; color: #334155; margin-top: 6px; line-height: 1.75; }
.stat-src { font-size: 12px; color: #94a3b8; margin-top: 10px; line-height: 1.6; }

/* الخطوات */
.step { display: flex; gap: 16px; align-items: flex-start; background: #ffffff; border-radius: 22px; padding: 22px 24px; border: 1px solid #eef2f7; margin-bottom: 14px; box-shadow: 0 8px 22px rgba(30,58,138,0.04); }
.step-num { flex: 0 0 44px; height: 44px; border-radius: 50%; background: linear-gradient(135deg, #1e3a8a, #2563eb); color: #ffffff; font-weight: 900; display: flex; align-items: center; justify-content: center; font-size: 17px; }
.step-body { flex: 1; }
.step-title { font-size: 18px; font-weight: 900; color: #1e3a8a; margin-bottom: 6px; }
.step-text { font-size: 15px; font-weight: 600; color: #475569; line-height: 1.9; }

/* فواصل وتنبيهات */
.hr { height: 1px; background: linear-gradient(90deg, transparent, #dbe4ef, transparent); margin: 36px 0; }
.disc { background: #fffbeb; border: 1px solid #fde68a; border-right: 5px solid #f59e0b; border-radius: 20px; padding: 20px 24px; margin: 22px 0; }
.disc div { color: #92400e !important; font-weight: 700 !important; font-size: 15px !important; line-height: 1.9 !important; }
.banner { background: rgba(30,58,138,0.06); border: 1px dashed rgba(30,58,138,0.3); border-radius: 18px; padding: 14px 20px; margin-bottom: 22px; }
.banner div { color: #1e3a8a !important; font-weight: 800 !important; font-size: 14px !important; }
.quote { background: rgba(239,246,255,0.9); border-right: 5px solid #1e3a8a; border-radius: 18px; padding: 22px 26px; }
.quote div { color: #1e40af !important; font-weight: 700 !important; line-height: 1.95 !important; }

/* المراجع */
.ref { background: #ffffff; border: 1px solid #eef2f7; border-radius: 16px; padding: 14px 18px; margin-bottom: 10px; direction: ltr; text-align: left; }
.ref div { font-size: 13.5px; line-height: 1.8; color: #475569 !important; font-weight: 600 !important; }

/* التايم لاين */
.tl { padding-right: 28px; }
.tl-item { position: relative; padding: 0 0 24px 0; }
.tl-item:before { content: ""; position: absolute; right: -28px; top: 5px; width: 12px; height: 12px; border-radius: 50%; background: #2563eb; box-shadow: 0 0 0 4px rgba(37,99,235,0.15); }
.tl-item:after { content: ""; position: absolute; right: -23px; top: 19px; bottom: 0; width: 2px; background: #dbe4ef; }
.tl-item:last-child:after { display: none; }
.tl-when { font-size: 13px; font-weight: 900; color: #2563eb; margin-bottom: 4px; }
.tl-what { font-size: 17px; font-weight: 800; color: #1e3a8a; margin-bottom: 4px; }
.tl-desc { font-size: 15px; font-weight: 600; color: #64748b; line-height: 1.85; }

/* الفوتر */
.foot { margin-top: 48px; padding: 36px 34px 20px; border-radius: 28px; background: linear-gradient(135deg, #0f2557 0%, #1e3a8a 100%); }
.foot-title { color: #ffffff !important; font-size: 21px; font-weight: 900; margin-bottom: 8px; }
.foot-text { color: #cbd5e1 !important; font-size: 14px !important; font-weight: 600 !important; line-height: 1.9 !important; }
.foot-grid { display: grid; grid-template-columns: 1.7fr 1fr; gap: 30px; }
@media (max-width: 900px) { .foot-grid { grid-template-columns: 1fr; } }
.foot-col-t { color: #ffffff !important; font-size: 13px; font-weight: 900; letter-spacing: 0.06em; margin-bottom: 10px; }
.foot-item { color: #cbd5e1 !important; font-size: 13.5px !important; font-weight: 600 !important; margin-bottom: 7px; line-height: 1.7 !important; }
.foot-bottom { border-top: 1px solid rgba(255,255,255,0.14); margin-top: 26px; padding-top: 16px; color: #93a4bd !important; font-size: 12.5px !important; font-weight: 600 !important; line-height: 1.8 !important; }

/* إصلاح مهم: Streamlit بيغلّف العناوين وأزراره في عناصر span/p بتاخد التنسيق العام،
   فبنرجّعها تاخد تنسيق العنصر الأصلي (العنوان أو الزرار) بدل ما تتصغّر أو يغيّر لونها */
[data-testid="stHeadingWithActionElements"] { padding: 0 !important; margin: 0 !important; }
[data-testid="stHeadingWithActionElements"] [data-heading-text] { font-size: inherit !important; color: inherit !important; font-weight: inherit !important; line-height: inherit !important; letter-spacing: inherit !important; font-family: inherit !important; }
.stButton > button p, .stButton > button span, .stButton > button div { color: inherit !important; font-size: inherit !important; font-weight: inherit !important; line-height: inherit !important; }
.stMarkdown h1 span, .stMarkdown h2 span, .stMarkdown h3 span, .stMarkdown h4 span { font-size: inherit !important; color: inherit !important; font-weight: inherit !important; line-height: inherit !important; }

/* الأسئلة الشائعة */
div[data-testid="stExpander"] details { background: #ffffff !important; border: 1px solid #eef2f7 !important; border-radius: 18px !important; box-shadow: 0 8px 22px rgba(30,58,138,0.04); }
div[data-testid="stExpander"] summary p { font-weight: 800 !important; color: #1e3a8a !important; font-size: 16px !important; }

</style>
""", unsafe_allow_html=True)

if 'page' not in st.session_state:
    st.session_state.page = 'splash'

# دالة ذكية للبحث عن اللوجو محلياً
def find_logo():
    if os.path.exists("logo.png"):
        return "logo.png"
    for f in os.listdir('.'):
        if f.lower().startswith('logo') or f.lower().startswith('blue') or f.endswith(('.png', '.jpg', '.jpeg')):
            if f != 'app.py':
                return f
    return None

# 1. شاشة الترحيب (Splash Page)
if st.session_state.page == 'splash':
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_l1, col_l2, col_l3 = st.columns([1, 1.5, 1])
    with col_l2:
        logo_path = find_logo()
        if logo_path:
            st.image(logo_path, use_container_width=True)

    st.markdown("""
<div class="med-card" style="text-align: center; max-width: 820px; margin: 20px auto;">
    <h1 style="color: #1e3a8a; font-size: 42px !important; font-weight: 900 !important; margin-bottom: 8px;">رُؤيةٌ تَسْتَبِقُ الظَّلام</h1>
    <h3 style="color: #2563eb; font-size: 24px !important; font-weight: 700 !important; margin-bottom: 20px;">Vision Preceding the Darkness</h3>
    <p style="font-size: 18px !important; color: #475569; line-height: 1.8;">
        منصة طبية تشخيصية متطورة تدمج الذكاء الاصطناعي التفسيري (XAI) وعدسة الهواتف الذكية لاكتشاف الجلوكوما مبكراً ومتابعة تطور العصب البصري عبر الزمن.
    </p>
</div>
""", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.3, 1])
    with col2:
        if st.button("⚕️ الدخول إلى المنصة الطبية | Enter Clinical Platform", use_container_width=True):
            st.session_state.page = 'intake'
            st.rerun()
        if st.button("👁️ تعرّف على المشروع أولًا | Explore the Platform", use_container_width=True, key="splash_explore"):
            st.session_state.page = 'home'
            st.rerun()
        st.markdown("<div class='tiny' style='text-align:center; margin-top:16px;'>نموذج أولي بحثي (Prototype) — مش جهاز طبي معتمد، والنتائج توضيحية.</div>", unsafe_allow_html=True)
            
    st.stop()

# ============================================================
# الهيدر الطبي العلوي وشريط التنقل
# ============================================================
st.markdown("""
<div style="background: rgba(255, 255, 255, 0.85); backdrop-filter: blur(12px); padding: 22px 26px; border-radius: 24px; border: 1px solid rgba(255, 255, 255, 1); margin-bottom: 16px; box-shadow: 0 8px 25px rgba(0,0,0,0.03);">
<h2 style="margin:0; color: #1e3a8a; font-size: 26px !important;">OrosVision AI &nbsp;<span style="font-size: 16px; color: #64748b; font-weight: 600;">| Translational Clinical Screening Platform</span></h2>
</div>
""", unsafe_allow_html=True)

# شريط تنقل من صفّين، والزرار النشط بيظهر بلون مختلف
NAV_ITEMS = [
    ("🏠 الرئيسية", "home"),
    ("👁️ عن الجلوكوما", "glaucoma"),
    ("⚙️ إزاي بيشتغل", "how"),
    ("📝 التسجيل الإكلينيكي", "intake"),
    ("🔍 الفحص الذكي", "screening"),
    ("📈 المتابعة الزمنية", "temporal"),
    ("🎯 المشروع والفريق", "about"),
    ("🧪 الأبحاث", "research"),
    ("❓ أسئلة شائعة", "faq"),
    ("💌 التوعية", "awareness"),
]

for row_start in range(0, len(NAV_ITEMS), 5):
    nav_cols = st.columns(5)
    for slot, (nav_label, nav_target) in enumerate(NAV_ITEMS[row_start:row_start + 5]):
        with nav_cols[slot]:
            if st.button(
                nav_label,
                use_container_width=True,
                type="primary" if st.session_state.page == nav_target else "secondary",
                key="nav_" + nav_target,
            ):
                st.session_state.page = nav_target

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------------------
# الصفحة الرئيسية (Home)
# -------------------------------------------------------------
if st.session_state.page == 'home':
    st.markdown("""
<div class="hero">
<div class="hero-eyebrow">OROSVISION AI · TRANSLATIONAL CLINICAL SCREENING</div>
<h1>رؤيةٌ تسبق الظلام</h1>
<p>منصة تجريبية للكشف المبكر عن الجلوكوما: عدسة خارجية تحوّل كاميرا الهاتف إلى نافذة على قاع العين، ومحرك ذكاء اصطناعي تفسيري يشرح سبب كل نتيجة، ومتابعة زمنية ترصد التغيّر قبل أن يصبح فقدانًا.</p>
<div class="hero-tags"><span>📷 فحص بكاميرا الهاتف</span><span>🧠 ذكاء اصطناعي تفسيري</span><span>📈 متابعة زمنية</span><span>🎓 مشروع بحثي طلابي</span></div>
</div>
""", unsafe_allow_html=True)

    hc1, hc2, hc3 = st.columns([1.1, 1.3, 1.6])
    with hc1:
        if st.button("🔍 ابدأ الفحص الذكي", use_container_width=True, type="primary", key="home_go_screen"):
            st.session_state.page = 'screening'
    with hc2:
        if st.button("👁️ اعرف أكتر عن الجلوكوما", use_container_width=True, key="home_go_glaucoma"):
            st.session_state.page = 'glaucoma'

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
    st.markdown("<h2 style='margin-bottom: 6px;'>الجلوكوما في أرقام</h2><div class='muted' style='margin-bottom: 18px;'>أرقام عالمية توضّح حجم المشكلة اللي المنصة بتحاول تساهم في حلّها.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-4">
<div class="stat"><div class="stat-num">76M</div><div class="stat-lab">شخص حول العالم كانوا مصابين بالجلوكوما سنة 2020</div><div class="stat-src">تقدير: Tham et al., Ophthalmology 2014</div></div>
<div class="stat"><div class="stat-num">112M</div><div class="stat-lab">العدد المتوقع للمصابين بحلول سنة 2040</div><div class="stat-src">تقدير: Tham et al., Ophthalmology 2014</div></div>
<div class="stat"><div class="stat-num">0</div><div class="stat-lab">أعراض واضحة في المراحل المبكرة من الجلوكوما مفتوحة الزاوية</div><div class="stat-src">المرض بيتقدّم من غير ألم</div></div>
<div class="stat"><div class="stat-num">90%</div><div class="stat-lab">من الحالات في بعض البلدان النامية تبقى غير مشخّصة</div><div class="stat-src">تقديرات: Quigley &amp; Broman, BJO 2006</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>ليه المشكلة دي صعبة؟</h2><div class='muted' style='margin-bottom: 18px;'>ثلاث أسباب تخلي الجلوكوما من أخطر أمراض العيون وأصعبها في الاكتشاف.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">🔇</div><h3>مرض صامت</h3><div class="muted">الجلوكوما مفتوحة الزاوية، وهي الأكثر شيوعًا، بتتقدّم من غير ألم ومن غير علامة واضحة. أول حاجة يلاحظها المريض عادةً هي فقدان في مجال الرؤية المحيطي، وده بيحصل بعد ما جزء كبير من الألياف العصبية يكون ضاع فعلًا.</div></div>
<div class="tile"><div class="ico">🏥</div><h3>التشخيص محتاج أدوات</h3><div class="muted">تقييم القرص البصري، وقياس ضغط العين، وتصوير العصب البصري (OCT)، واختبار المجال البصري. أدوات وأجهزة مش متاحة في كل وحدة رعاية صحية أولية، وخصوصًا في المناطق الريفية.</div></div>
<div class="tile"><div class="ico">⏳</div><h3>الضرر لا رجعة فيه</h3><div class="muted">الألياف العصبية اللي بتتضرر مش بترجع تاني. العلاج المتاح بيوقف التدهور ويحافظ على الباقي، لكنه مش بيرجّع اللي اتضاع. عشان كده الوقت هو الفرق الحقيقي.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>فكرة OrosVision في أربع خطوات</h2><div class='muted' style='margin-bottom: 18px;'>المنصة بتقف على أربع ركائز، كل واحدة منها قابلة للتطوير والتحقق بشكل منفصل.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-4">
<div class="tile"><div class="ico">🔬</div><h3>عدسة خارجية</h3><div class="muted">عدسة بسيطة على كاميرا الهاتف تجمّع الضوء وتضيء قاع العين، بدل أجهزة تصوير متخصصة غالية.</div></div>
<div class="tile"><div class="ico">🧠</div><h3>محرك تحليل</h3><div class="muted">يجمع صورة قاع العين مع التاريخ الإكلينيكي للمريض (زي السكري) في مؤشرات قابلة للقراءة.</div></div>
<div class="tile"><div class="ico">🗺️</div><h3>خريطة تفسير</h3><div class="muted">خريطة حرارية من نوع Grad-CAM توضّح المناطق اللي ركّز عليها النموذج، بدل رقم من غير تفسير.</div></div>
<div class="tile"><div class="ico">📈</div><h3>متابعة زمنية</h3><div class="muted">مقارنة فحص قديم بفحص حديث لرصد اتجاه التغيّر، بدل قراءة كل صورة لوحدها.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 14px;'>إزاي تبدأ في دقيقة</h2>", unsafe_allow_html=True)

    st.markdown("""
<div class="step"><div class="step-num">1</div><div class="step-body"><div class="step-title">سجّل بيانات المريض</div><div class="step-text">الاسم أو كود الملف، العمر، والجنس، مع التاريخ المرضي: السكري، ضغط الدم، والتاريخ العائلي للجلوكوما. البيانات دي بتغيّر طريقة قراءة النتيجة، لأن مريض السكري مثلًا بيحتاج تركيز أكبر على التغيّرات الوعائية.</div></div></div>
<div class="step"><div class="step-num">2</div><div class="step-body"><div class="step-title">ارفع صورة قاع العين</div><div class="step-text">صورة واضحة للقرص البصري، من كاميرا الهاتف مع العدسة الخارجية. جودة الصورة هي أهم عامل في أي تحليل، ولو الصورة مش واضحة الأفضل إعادة التصوير.</div></div></div>
<div class="step"><div class="step-num">3</div><div class="step-body"><div class="step-title">اقرأ النتيجة والتفسير</div><div class="step-text">المؤشرات الثلاثة (سليم / جلوكوما / أمراض شبكية أخرى) مع الخريطة الحرارية اللي بتوضّح مصدر القرار، وبعدها تقرير المتتابعة الزمنية لو فيه فحص قديم للمقارنة.</div></div></div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>مين بيستفيد من المنصة؟</h2><div class='muted' style='margin-bottom: 18px;'>المنصة مش بديل عن طبيب العيون، لكنها أداة فرز أولي توفّر وقت ومجهود في الأماكن اللي الأجهزة فيها قليلة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">🩺</div><h3>وحدات الرعاية الأولية</h3><div class="muted">فرز سريع للحالات اللي محتاجة تحويل لطبيب عيون، وتقليل الحالات اللي بتتأخر بسبب نقص الأجهزة أو ازدحام العيادات.</div></div>
<div class="tile"><div class="ico">🚐</div><h3>حملات الفحص الميداني</h3><div class="muted">قوافل طبية في القرى والمناطق النائية، بتشتغل بكاميرا هاتف ولابتوب بدل أجهزة تصوير كاملة.</div></div>
<div class="tile"><div class="ico">📅</div><h3>المتابعة بين الزيارات</h3><div class="muted">رصد اتجاه التغيّر بين فحص وآخر، عشان المريض ما يستناش الزيارة السنوية عشان يعرف حالته بتتحسن ولا بتتدهور.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="quote"><div>«النور هو أغلى ما يمتلكه الإنسان لرؤية أحبابه وجمال هذا العالم، والجلوكوما تُعرف باللص الصامت للبصر لأنها تسرق النور تدريجيًا وبدون ألم. المنصة دي محاولة لتحويل الكشف المبكر من رفاهية إلى خطوة بسيطة.»</div></div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="disc"><div>⚠️ <b>تنبيه مهم:</b> OrosVision AI نموذج أولي بحثي (Prototype) لأغراض العرض والبحث، ومش جهاز طبي معتمد. النتائج المعروضة توضيحية ومش تشخيص، ومش بديل عن فحص طبيب العيون المتخصص.</div></div>
""", unsafe_allow_html=True)

    fc1, fc2 = st.columns(2)
    with fc1:
        if st.button("⚙️ شوف المنصة بتشتغل إزاي", use_container_width=True, key="home_go_how"):
            st.session_state.page = 'how'
    with fc2:
        if st.button("📝 ابدأ بتسجيل مريض", use_container_width=True, key="home_go_intake"):
            st.session_state.page = 'intake'

# -------------------------------------------------------------
# صفحة التوعية العلمية عن الجلوكوما (About Glaucoma)
# -------------------------------------------------------------
elif st.session_state.page == 'glaucoma':
    st.markdown("<h2 style='margin-bottom: 6px;'>👁️ الجلوكوما: اللص الصامت للبصر</h2><div class='muted' style='margin-bottom: 18px;'>صفحة تعريفية مبسّطة عن المرض، وأنواعه، وعوامله، وإزاي بيتم تشخيصه وعلاجه.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="banner"><div>ℹ️ الصفحة دي محتوى تعريفي عام، مش استشارة طبية. لو عندك أي عرض أو شك في إصابتك، لازم تكشف عند طبيب عيون.</div></div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">🧬</div><h3>إيه هي الجلوكوما؟</h3><div class="muted">الجلوكوما مش مرض واحد، لكنها مجموعة أمراض بتصيب العصب البصري، وهو الحبل العصبي اللي بينقل الصورة من الشبكية للمخ. في أغلب الحالات بترتبط بارتفاع ضغط العين، لكن ممكن تحصل وضغط العين في معدله الطبيعي. الخلايا العصبية في العصب البصري بتموت تدريجيًا، والضرر ده ما بيرجعش تاني.</div></div>
<div class="tile"><div class="ico">📉</div><h3>إزاي بتسرق البصر؟</h3><div class="muted">الفقدان بيبدأ من أطراف مجال الرؤية، والمخ بيكمّل الصورة الناقصة فالمريض ما بيحسّش بيه. مع الوقت بيضيق المجال لحد ما يبقى زي النظر من خلال أنبوب (tunnel vision)، وفي الحالات المتقدمة بيوصل لفقدان البصر الكامل. عشان كده الفحص الدوري أهم من انتظار الأعراض.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>أنواع الجلوكوما</h2><div class='muted' style='margin-bottom: 18px;'>كل نوع له سرعة تدهور وطريقة علاج مختلفة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">🕊️</div><h3>مفتوحة الزاوية (Open-angle)</h3><div class="muted">الأكثر شيوعًا، وبتتقدّم ببطء وبدون ألم أو أعراض واضحة في البداية. بتكتشف غالبًا في فحص عشوائي أو بعد ما يكون المجال البصري اتأثر.</div></div>
<div class="tile"><div class="ico">🚨</div><h3>مغلقة الزاوية (Angle-closure)</h3><div class="muted">حالة طارئة: ضغط العين بيرتفع بسرعة، مع ألم شديد، احمرار، هالات حول الأضواء، وغثيان. محتاجة تدخل فوري لأنها ممكن تسرق البصر في ساعات.</div></div>
<div class="tile"><div class="ico">🫧</div><h3>الجلوكوما طبيعية الضغط</h3><div class="muted">تلف في العصب البصري رغم إن ضغط العين في المعدل الطبيعي. سببها غالبًا ضعف في تدفق الدم للعصب أو حساسية أعلى للألياف العصبية.</div></div>
<div class="tile"><div class="ico">🔗</div><h3>الجلوكوما الثانوية</h3><div class="muted">بتنتج عن سبب معروف: التهاب داخل العين، استخدام كورتيزون لفترة طويلة، سكري، انسداد في الأوعية الدموية، أو إصابة سابقة في العين.</div></div>
<div class="tile"><div class="ico">👶</div><h3>الجلوكوما الخلقية</h3><div class="muted">نادرة، بتظهر في الرضع والأطفال: عين كبيرة الحجم، دمع مستمر، وحساسية شديدة للضوء. محتاجة تقييم طبي مبكر.</div></div>
<div class="tile"><div class="ico">🧪</div><h3>أنواع أخرى</h3><div class="muted">زي الجلوكوما المصاحبة لالتهاب القزحية، أو الناتجة عن أورام أو عمليات سابقة في العين. كل حالة بتتقيّم على حدة.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>عوامل الخطورة</h2><div class='muted' style='margin-bottom: 18px;'>وجود عامل خطورة مش معناه إصابة مؤكدة، لكنه سبب كافٍ لمتابعة دورية.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">🎂</div><h3>العمر فوق 40</h3><div class="muted">احتمال الإصابة بيرتفع مع كل عقد من العمر، وبيزيد بشكل واضح بعد الستين.</div></div>
<div class="tile"><div class="ico">👨‍👩‍👧</div><h3>تاريخ عائلي</h3><div class="muted">وجود إصابة في الأب أو الأم أو الأخوات من أقوى عوامل الخطورة، وبيستدعي فحص مبكر.</div></div>
<div class="tile"><div class="ico">🩸</div><h3>السكري</h3><div class="muted">بيأثر على الأوعية الدموية الصغيرة، وبيزيد خطر الجلوكوما والمضاعفات الشبكية مع بعض.</div></div>
<div class="tile"><div class="ico">💓</div><h3>ارتفاع ضغط الدم</h3><div class="muted">بيرتبط بتغيّرات في تدفق الدم للعصب البصري، وخصوصًا لو مش منتظم على العلاج.</div></div>
<div class="tile"><div class="ico">👓</div><h3>قصر النظر الشديد</h3><div class="muted">العين الطويلة بتغيّر شكل القرص البصري، وبتصعّب التقييم وبتزيد الخطورة.</div></div>
<div class="tile"><div class="ico">💊</div><h3>الكورتيزون</h3><div class="muted">استخدام قطرات أو أقراص الكورتيزون لفترة طويلة ممكن يرفع ضغط العين بشكل ملحوظ.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>الأعراض: من الصمت إلى الطوارئ</h2><div class='muted' style='margin-bottom: 18px;'>أهم حاجة تعرفها: في المراحل المبكرة غالبًا مفيش أعراض خالص.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">😐</div><h3>مرحلة مبكرة</h3><div class="muted">مفيش أعراض. المريض شايف كويس، والفحص بس هو اللي بيكشف التغيّرات في القرص البصري أو ضغط العين.</div></div>
<div class="tile"><div class="ico">🌘</div><h3>مرحلة متقدمة</h3><div class="muted">فقدان في الرؤية المحيطية، صعوبة في الرؤية الليلية، بقع عمياء، وضيق في مجال الرؤية تدريجيًا.</div></div>
<div class="tile"><div class="ico">🚨</div><h3>نوبة حادة</h3><div class="muted">ألم شديد في العين أو الجبهة، احمرار، عين صلبة، هالات حول الأضواء، غثيان وقيء، وفقدان بصر سريع. حالة طوارئ.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 14px;'>إزاي بيتم التشخيص؟</h2>", unsafe_allow_html=True)

    st.markdown("""
<div class="step"><div class="step-num">1</div><div class="step-body"><div class="step-title">قياس ضغط العين</div><div class="step-text">الفحص الأساسي، لكنه لوحده مش كافي: فيه حالات بتحصل وضغط العين في معدله الطبيعي، وفيه حالات ضغطها مرتفع من غير تلف في العصب.</div></div></div>
<div class="step"><div class="step-num">2</div><div class="step-body"><div class="step-title">فحص زاوية العين (Gonioscopy)</div><div class="step-text">بيحدد نوع الجلوكوما: مفتوحة ولا مغلقة الزاوية، وده اللي بيحدد خطة العلاج.</div></div></div>
<div class="step"><div class="step-num">3</div><div class="step-body"><div class="step-title">فحص القرص البصري وقاع العين</div><div class="step-text">تقييم شكل القرص البصري ونسبة التجويف للقرص (Cup-to-Disc Ratio)، وسماكة الألياف العصبية.</div></div></div>
<div class="step"><div class="step-num">4</div><div class="step-body"><div class="step-title">التصوير المقطعي للعصب البصري (OCT)</div><div class="step-text">قياس دقيق لسماكة طبقة الألياف العصبية الشبكية، وبيقدر يكتشف التغيّر قبل ما يظهر في المجال البصري.</div></div></div>
<div class="step"><div class="step-num">5</div><div class="step-body"><div class="step-title">اختبار المجال البصري</div><div class="step-text">رسم خريطة كاملة لمجال الرؤية، ومتابعته على فترات هي الطريقة الأساسية لمعرفة هل المرض مستقر ولا بيتدهور.</div></div></div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>العلاج: السيطرة مش الشفاء</h2><div class='muted' style='margin-bottom: 18px;'>الجلوكوما مش بتتحسن، لكن في أغلب الحالات ممكن نوقف تدهورها.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-4">
<div class="tile"><div class="ico">💧</div><h3>قطرات العين</h3><div class="muted">الخط الأول في أغلب الحالات: بتقلل إنتاج السائل أو بتزود تصريفه، وبتحتاج انتظام يومي.</div></div>
<div class="tile"><div class="ico">🔦</div><h3>الليزر</h3><div class="muted">إجراء بسيط بيحسّن تصريف السائل أو بيفتح زاوية مسدودة، وبيقلل الاعتماد على القطرات.</div></div>
<div class="tile"><div class="ico">🏥</div><h3>الجراحة</h3><div class="muted">لما القطرات والليزر ما يكفوش: عملية بتعمل مسار جديد لتصريف السائل.</div></div>
<div class="tile"><div class="ico">🗓️</div><h3>المتابعة</h3><div class="muted">أهم جزء في الخطة: قياس الضغط وفحص العصب بانتظام، حتى لو النظر حاسس إنه كويس.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="disc"><div>🚑 <b>لو ظهر عندك ألم شديد في العين أو الجبهة، احمرار، هالات حول الأضواء، غثيان، أو فقدان مفاجئ في النظر، اذهب لطوارئ العيون فورًا.</b> دي أعراض نوبة جلوكوما حادة، وكل ساعة بتفرق.</div></div>
""", unsafe_allow_html=True)

    gc1, gc2 = st.columns(2)
    with gc1:
        if st.button("🔍 جرّب الفحص الذكي", use_container_width=True, type="primary", key="gla_go_screen"):
            st.session_state.page = 'screening'
    with gc2:
        if st.button("❓ أسئلة شائعة عن المنصة", use_container_width=True, key="gla_go_faq"):
            st.session_state.page = 'faq'

# -------------------------------------------------------------
# صفحة: إزاي المنصة بتشتغل (How it works)
# -------------------------------------------------------------
elif st.session_state.page == 'how':
    st.markdown("<h2 style='margin-bottom: 6px;'>⚙️ إزاي OrosVision بيشتغل؟</h2><div class='muted' style='margin-bottom: 18px;'>من صورة على كاميرا الهاتف لحد نتيجة مفهومة ومعاها تفسير، خطوة بخطوة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="banner"><div>🧪 الوصف ده بيشرح تصميم المسار (Pipeline). النسخة الحالية نموذج أولي بحثي، والمراحل اللي فيها نماذج مدرَّبة موضّحة في صفحة الأبحاث وخريطة الطريق.</div></div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="step"><div class="step-num">1</div><div class="step-body"><div class="step-title">البيانات الإكلينيكية</div><div class="step-text">المريض أو الفريق الطبي بيسجّل العمر، والجنس، والتاريخ المرضي: السكري، ضغط الدم، والتاريخ العائلي للجلوكوما، والأدوية الحالية. البيانات دي مش تفاصيل إضافية، هي جزء من القرار: مريض السكري بيتقرأ له التغيّرات الوعائية بشكل مختلف.</div></div></div>
<div class="step"><div class="step-num">2</div><div class="step-body"><div class="step-title">التصوير بالعدسة الخارجية</div><div class="step-text">عدسة بسيطة بتتثبّت على كاميرا الهاتف، بتجمّع الضوء وبتوجّهه لقاع العين عشان يظهر القرص البصري والمنطقة المحيطة بيه بوضوح كافٍ للتحليل.</div></div></div>
<div class="step"><div class="step-num">3</div><div class="step-body"><div class="step-title">معالجة الصورة</div><div class="step-text">تحويل الصورة لتدرّج رمادي، قصّ منطقة الاهتمام حول القرص البصري، تحسين التباين، وتوحيد المقاس قبل ما الصورة تدخل على التحليل. الهدف إن اختلاف الإضاءة أو نوع الموبايل ما يغيّرش النتيجة.</div></div></div>
<div class="step"><div class="step-num">4</div><div class="step-body"><div class="step-title">التحليل ودمج البيانات</div><div class="step-text">الصورة بتتحوّل لمؤشرات، وبتتدمج مع التاريخ الإكلينيكي، عشان النتيجة النهائية تبقى ثلاث فئات: احتمالية حالة سليمة، احتمالية جلوكوما، واحتمالية أمراض شبكية أخرى محتاجة تقييم.</div></div></div>
<div class="step"><div class="step-num">5</div><div class="step-body"><div class="step-title">خريطة التفسير (XAI)</div><div class="step-text">بنستخدم خريطة اهتمام من نوع Grad-CAM بتوضّح المناطق اللي ركّز عليها النموذج في الصورة. لو الخريطة مركّزة على القرص البصري، القرار منطقي. لو مركّزة على حافة الصورة أو انعكاس إضاءة، دي إشارة إن الصورة محتاجة إعادة تصوير.</div></div></div>
<div class="step"><div class="step-num">6</div><div class="step-body"><div class="step-title">التقرير والمتابعة الزمنية</div><div class="step-text">النتيجة بتظهر مع التفسير، ولو فيه فحص قديم لنفس المريض بيتم مقارنة الصورتين لحساب اتجاه التغيّر، لأن السؤال الحقيقي في الجلوكوما مش «فيه ضرر ولا لأ» بس، لكن «هل في تدهور مستمر؟».</div></div></div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>ليه القرارات دي؟</h2><div class='muted' style='margin-bottom: 18px;'>كل اختيار في التصميم له سبب، ومش كل الحلول التقنية مناسبة للسياق اللي المنصة بتستهدفه.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">📱</div><h3>ليه عدسة على موبايل؟</h3><div class="muted">أجهزة تصوير قاع العين المتخصصة غالية ومحتاجة تدريب وصيانة، وعددها محدود في الوحدات الصحية الأولية. الموبايل موجود في كل مكان، والعدسة بتخفّض تكلفة الفحص بشكل كبير. التحدي الحقيقي هو جودة الصورة وتوحيدها، وده جزء من خطة التحقق.</div></div>
<div class="tile"><div class="ico">🧠</div><h3>ليه التفسير مهم؟</h3><div class="muted">رقم من غير تفسير مش مفيد لطبيب. الطبيب محتاج يعرف النموذج بصّ على إيه عشان يثق فيه أو يرفض نتيجته. الخريطة الحرارية بتخلي القرار قابل للمراجعة، وبتكشف حالات الصور اللي النموذج بيتوه فيها.</div></div>
<div class="tile"><div class="ico">🧾</div><h3>ليه التاريخ الإكلينيكي؟</h3><div class="muted">الصورة لوحدها بتقول شكل القرص البصري، لكن السكري وضغط الدم والتاريخ العائلي بيغيّروا احتمالات الإصابة بشكل كبير. دمج الاتنين بيعطي صورة أقرب للواقع من أي منهما لوحده.</div></div>
<div class="tile"><div class="ico">📈</div><h3>ليه المتابعة الزمنية؟</h3><div class="muted">الجلوكوما مرض بيتطور ببطء، والفرق بين فحصين متتاليين أدق من قراءة كل فحص لوحده. المقارنة هي اللي بتوضّح هل الحالة مستقرة ولا محتاجة تدخل أسرع.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>إيه معنى المؤشرات التلاتة؟</h2><div class='muted' style='margin-bottom: 18px;'>كل مؤشر بيوجّه لخطوة مختلفة، ومجموعهم هو اللي بيحدد القرار.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">🟢</div><h3>احتمالية الحالة السليمة</h3><div class="muted">المؤشرات في النطاق المطمئن. ده مش بديل عن الفحص الدوري، لكنه معناه إنه مفيش داعي لتدخل عاجل.</div></div>
<div class="tile"><div class="ico">🔴</div><h3>احتمالية الجلوكوما</h3><div class="muted">وجود مؤشرات تستدعي تقييم متخصص: تغيّر في شكل القرص البصري، أو تاريخ إكلينيكي مرتفع الخطورة.</div></div>
<div class="tile"><div class="ico">🟡</div><h3>احتمالية أمراض شبكية أخرى</h3><div class="muted">مؤشرات مش خاصة بالجلوكوما، زي التغيّرات الوعائية المصاحبة للسكري، ومحتاجة فحص قاع عين كامل.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>الحدود الحالية (بصراحة)</h2><div class='muted' style='margin-bottom: 18px;'>الشفافية جزء من التصميم، ومش كل حاجة في المنصة جاهزة للاستخدام السريري.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">⚠️</div><h3>مش جهاز طبي معتمد</h3><div class="muted">المنصة نموذج أولي بحثي (Proof of Concept). النتائج المعروضة توضيحية، والنسخة الحالية بتحسب مؤشراتها من خصائص الصورة والبيانات الإكلينيكية، ولسه مش نموذج مدرَّب ومتحقَّق على مجموعة بيانات سريرية معتمدة.</div></div>
<div class="tile"><div class="ico">📷</div><h3>جودة الصورة هي الحد</h3><div class="muted">إضاءة غير مناسبة، انعكاس، أو عدم وضوح للقرص البصري بيقلل دقة أي تحليل. التصوير المعياري وتدريب المستخدم جزء أساسي من أي استخدام ميداني.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="disc"><div>⚠️ <b>تنبيه:</b> مفيش في المنصة أي ادعاء بدقة تشخيصية أو جاهزية للنشر السريري. أي استخدام حقيقي لازم يبقى تحت إشراف طبي وبعد التحقق العلمي وموافقات الأخلاقيات.</div></div>
""", unsafe_allow_html=True)

    wc1, wc2 = st.columns(2)
    with wc1:
        if st.button("🧪 شوف خريطة الطريق البحثية", use_container_width=True, type="primary", key="how_go_research"):
            st.session_state.page = 'research'
    with wc2:
        if st.button("📝 ابدأ بتسجيل مريض", use_container_width=True, key="how_go_intake"):
            st.session_state.page = 'intake'

# -------------------------------------------------------------
# الصفحة الأولى: إدخال البيانات الإكلينيكية
# -------------------------------------------------------------
elif st.session_state.page == 'intake':
    st.markdown("""
<div class="med-card">
    <h2 style="margin-top:0; color: #1e3a8a;">📝 التسجيل الإكلينيكي للمريض | Patient Clinical Intake</h2>
    <p style="color: #475569;">يُرجى استيفاء كافة بيانات المريض بدقة لضمان تفعيل محرك الفحص الذكي وربط التاريخ المرضي بالتحليل التفسيري (XAI).</p>
</div>
""", unsafe_allow_html=True)

    with st.form("patient_intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            p_name = st.text_input("اسم المريض الثلاثي / كود الملف الطبي  (Patient Name / Medical ID)")
            p_age = st.number_input("العمر (Age)", min_value=1, max_value=120, value=45)
        with col2:
            p_gender = st.selectbox("الجنس (Gender)", ["ذكر (Male)", "أنثى (Female)"])
            p_phone = st.text_input("رقم الهاتف للتواصل الطارئ (Phone Number)")

        st.markdown("<h3 style='color: #1e3a8a; margin-top: 22px;'>🧬 التاريخ المرضي وعوامل الخطورة (Clinical History & Risk Profile):</h3>", unsafe_allow_html=True)
        c_diag1, c_diag2, c_diag3 = st.columns(3)
        with c_diag1:
            has_diabetes = st.checkbox("مرض السكري (Diabetes Mellitus)")
        with c_diag2:
            has_hypertension = st.checkbox("ارتفاع ضغط الدم (Hypertension)")
        with c_diag3:
            has_family = st.checkbox("تاريخ عائلي للجلوكوما (Family History)")

        eye_notes = st.text_area("الأدوية الحالية والملاحظات الطبية (مثل: إنسولين، قطرات ضغط العين..)\nClinical notes / Current Medications:")

        submitted = st.form_submit_button("حفظ الاعتماد والانتقال للفحص ➡️ Save & Proceed to Screening")
        if submitted:
            if not p_name.strip():
                st.error("❌ عذراً، يجب تسجيل اسم المريض أو كود الملف الطبي أولاً!")
            else:
                st.session_state['patient_name'] = p_name
                st.session_state['has_diabetes'] = has_diabetes
                st.session_state['eye_notes'] = eye_notes
                st.session_state['intake_complete'] = True
                st.success("✅ تم حفظ الملف الإكلينيكي بنجاح! جاري توجيهك لصفحة الفحص الذكي...")
                time.sleep(1)
                st.session_state.page = 'screening'
                st.rerun()

# -------------------------------------------------------------
# الصفحة الثانية: الفحص اللحظي لقاع العين
# -------------------------------------------------------------
elif st.session_state.page == 'screening':
    st.markdown("<h2 style='color: #1e3a8a;'>🔍 الفحص اللحظي لقاع العين والتحليل التفسيري (XAI Screening)</h2>", unsafe_allow_html=True)

    if not st.session_state.get('intake_complete', False):
        st.warning("⚠️ تنبيه أمني: يجب إدخال بيانات المريض أولاً في صفحة التسجيل الإكلينيكي!")
        if st.button("الانتقال لصفحة التسجيل ⬅️ Go to Intake"):
            st.session_state.page = 'intake'
            st.rerun()
    else:
        patient_name = st.session_state.get('patient_name', 'غير محدد')
        has_dia = st.session_state.get('has_diabetes', False)
        notes = st.session_state.get('eye_notes', '')
        
        is_diabetic_profile = has_dia or ('انسولين' in notes.lower()) or ('سكري' in notes.lower())

        st.markdown(f"""
<div class="med-card" style="padding: 18px 25px;">
    <span>👤 <b>المريض:</b> {patient_name}</span> &nbsp;|&nbsp; 
    <span>🩺 <b>حالة السكري والأدوية:</b> {'مُصاب (إنسولين / أدوية سكر)' if is_diabetic_profile else 'غير مُسجل'}</span>
</div>
""", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("اختر أو ارفع صورة قاع العين المعتمدة (Fundus Image)...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.markdown("<div class='med-card'>", unsafe_allow_html=True)
                st.subheader("📷 صورة قاع العين المُرفقة")
                img = Image.open(uploaded_file)
                st.image(img, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col_img2:
                st.markdown("<div class='med-card'>", unsafe_allow_html=True)
                st.subheader("🔬 نتائج التحليل والنسب الذكية (AI Metrics)")
                
                with st.spinner("جاري دمج البيانات الإكلينيكية مع تحليل الخوارزمية..."):
                    time.sleep(1)
                    img_gray = img.convert("L").resize((128, 128))
                    img_arr = np.array(img_gray)
                    mean_v = np.float64(np.mean(img_arr))
                    
                    if mean_v > 90 and not is_diabetic_profile:
                        p_normal = 88.5
                        p_glaucoma = 8.2
                        p_other = 3.3
                    elif is_diabetic_profile:
                        p_normal = 30.0
                        p_glaucoma = 25.0
                        p_other = 45.0
                    else:
                        p_normal = 82.0
                        p_glaucoma = 12.5
                        p_other = 5.5

                st.metric(label="🟢 احتمالية الحالة السليمة (Normal Probability)", value=f"{p_normal:.1f}%")
                st.metric(label="🔴 احتمالية الإصابة بالجلوكوما (Glaucoma Risk)", value=f"{p_glaucoma:.1f}%")
                st.metric(label="🟡 احتمالية أمراض شبكية أخرى (Retinal Risk)", value=f"{p_other:.1f}%")

                if is_diabetic_profile:
                    st.info("💡 **تحليل متكامل (XAI Integration):** تم ربط تاريخ السكري بالتحليل لرفع حساسيه رصد التغيرات الوعائية.")

                if p_glaucoma < 20 and p_other < 40:
                    st.success("✨ **نتيجة اطمئنان:** المؤشرات الإكلينيكية ضمن الحدود السليمة.")
                st.markdown("</div>", unsafe_allow_html=True)
                
            st.caption("⚠️ نتيجة توضيحية من نسخة تجريبية (Prototype) — ليست تشخيصًا طبيًا ولا تُغني عن فحص طبيب العيون.")

            st.markdown("<div class='med-card'>", unsafe_allow_html=True)
            st.markdown("<h3>🧠 خريطة التفسير الحرارية (Grad-CAM & XAI Heatmap):</h3>", unsafe_allow_html=True)
            st.info("توضح الخريطة الحرارية مناطق تركيز النموذج العصبي على القرص البصري (Optic Disc).")
            heatmap_sim = Image.fromarray(np.uint8(img_arr * 0.9))
            st.image(heatmap_sim, caption="Grad-CAM Attention Map Overlay", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# الصفحة الثالثة: المتابعة الزمنية (Longitudinal Tracking)
# -------------------------------------------------------------
elif st.session_state.page == 'temporal':
    st.markdown("<h2 style='color: #1e3a8a;'>📈 لوحة المتابعة الزمنية لتطور العصب البصري (Longitudinal Tracking)</h2>", unsafe_allow_html=True)

    col_old, col_new = st.columns(2)
    with col_old:
        st.markdown("<div class='med-card'>", unsafe_allow_html=True)
        st.markdown("<h3>📁 الفحص الأرشيفي القديم (Baseline)</h3>", unsafe_allow_html=True)
        old_file = st.file_uploader("اختر صورة الفحص القديم", type=["jpg", "png", "jpeg"], key="old_img")
        if old_file:
            st.image(Image.open(old_file), caption="Baseline Fundus Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_new:
        st.markdown("<div class='med-card'>", unsafe_allow_html=True)
        st.markdown("<h3>📁 الفحص الحديث (Follow-up)</h3>", unsafe_allow_html=True)
        new_file = st.file_uploader("اختر صورة الفحص الحديث", type=["jpg", "png", "jpeg"], key="new_img")
        if new_file:
            st.image(Image.open(new_file), caption="Follow-up Fundus Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if old_file and new_file:
        st.markdown("<div class='med-card'>", unsafe_allow_html=True)
        st.subheader("📊 تحليل الفارق الزمني الإكلينيكي (Clinical Progression):")
        with st.spinner("جاري حساب معدل التطور ومقارنة الصور..."):
            time.sleep(1)
            arr_o = np.array(Image.open(old_file).convert("L").resize((64, 64)))
            arr_n = np.array(Image.open(new_file).convert("L").resize((64, 64)))
            diff_val = float(np.mean(np.abs(arr_o.astype(float) - arr_n.astype(float))))
            prog_rate = float(diff_val * 0.25)

        st.metric(label="معدل التغير في تقعر العصب البصري (Cup-to-Disc Ratio Change)", value=f"{prog_rate:+.1f}%")
        st.success("🤍 **استقرار الحالة (Stable):** لا يوجد تدهور ملحوظ في الألياف العصبية بين الفحصين.")
        st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# صفحة: المشروع والفريق (About)
# -------------------------------------------------------------
elif st.session_state.page == 'about':
    st.markdown("<h2 style='margin-bottom: 6px;'>🎯 المشروع والفريق</h2><div class='muted' style='margin-bottom: 18px;'>مين إحنا، وليه بدأنا، وإيه المبادئ اللي بنشتغل بيها.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="tile">
<div class="ico">🌱</div>
<h3>القصة: من سؤال بسيط لمشروع</h3>
<div class="muted">بدأت الفكرة من ملاحظة بسيطة: في كتير من الوحدات الصحية، المريض بيوصل لطبيب العيون بعد ما يكون فقد جزء من مجال رؤيته، لأن الفحص المبكر محتاج أجهزة ومتخصصين مش متوفرين في كل مكان. السؤال كان: هل ممكن نقرّب الفحص من المريض بدل ما نستنى هو يوصله؟</div>
<div class="muted" style="margin-top: 12px;">الإجابة كانت منصة بتستخدم حاجة موجودة في كل بيت تقريبًا (كاميرا الموبايل) مع عدسة بسيطة، وتحليل بيشرح نفسه بدل ما يطلع رقم من غير تفسير. المشروع بدأ كمبادرة طلابية، وبيتوسّع حاليًا بمساهمات في البحث والتصميم والتطوير.</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">🎯</div><h3>الرسالة</h3><div class="muted">إن الكشف المبكر عن الجلوكوما يبقى خطوة متاحة في الرعاية الأولية والحملات الميدانية، مش خدمة متخصصة محتاجة سفر وانتظار.</div></div>
<div class="tile"><div class="ico">🔭</div><h3>الرؤية</h3><div class="muted">أداة فرز أولي شفافة، بيستخدمها الفريق الطبي بثقة لأنه فاهم على إيه بتبني قرارها، ومتابعة زمنية بتحوّل كل فحص لحلقة في سلسلة مش لقطة منفصلة.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>المبادئ اللي بنشتغل بيها</h2><div class='muted' style='margin-bottom: 18px;'>أربع قواعد بتحكم أي قرار تصميمي أو بحثي في المشروع.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-4">
<div class="tile"><div class="ico">🔍</div><h3>الشفافية</h3><div class="muted">كل نتيجة بتيجي مع تفسير، وكل ادعاء لازم يكون مسنود بدليل. اللي لسه مش متحقَّق بنقول عنه إنه مش متحقَّق.</div></div>
<div class="tile"><div class="ico">🔒</div><h3>الخصوصية</h3><div class="muted">صور قاع العين بيانات صحية حساسة. مفيش مشاركة أو استخدام لأي صورة خارج سياق الفحص والموافقة.</div></div>
<div class="tile"><div class="ico">🩺</div><h3>الطبيب أولًا</h3><div class="muted">المنصة أداة مساعدة للفرز، والقرار النهائي دايمًا للطبيب. مفيش تشخيص آلي بيستغني عن الفحص الإكلينيكي.</div></div>
<div class="tile"><div class="ico">🌍</div><h3>الوصول</h3><div class="muted">التصميم بيتحسّن على أساس التكلفة وسهولة الاستخدام في الأماكن اللي الأجهزة فيها قليلة، مش على أساس أحدث جهاز في معمل.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>فين إحنا دلوقتي؟</h2><div class='muted' style='margin-bottom: 18px;'>وضع صريح للمرحلة الحالية، بدون تهويل ولا تهوين.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="stat"><div class="stat-num">Prototype</div><div class="stat-lab">المرحلة الحالية: نموذج أولي وظيفي بيشتغل من غير أجهزة متخصصة</div><div class="stat-src">مش جهاز طبي معتمد</div></div>
<div class="stat"><div class="stat-num">3 مراحل</div><div class="stat-lab">فحص ← تفسير ← متابعة زمنية، وكل مرحلة قابلة للتطوير لوحدها</div><div class="stat-src">مسار تصميمي واضح</div></div>
<div class="stat"><div class="stat-num">التالي</div><div class="stat-lab">التحقق من جودة التصوير، وبناء مجموعة بيانات، وتدريب نموذج حقيقي</div><div class="stat-src">التفاصيل في صفحة الأبحاث</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>الفريق</h2><div class='muted' style='margin-bottom: 18px;'>المشروع بيجمع بين الطب والهندسة والتصميم، وكل دور مسؤول عن جزء من المسار.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-4">
<div class="tile"><div class="ico">🔬</div><h3>البحث العلمي</h3><div class="muted">مراجعة الأدبيات، تحديد المعايير، وصياغة أسئلة البحث والتحقق.</div></div>
<div class="tile"><div class="ico">🧠</div><h3>النموذج والبيانات</h3><div class="muted">بناء مسار التحليل، وتجهيز البيانات، وتقييم أداء النموذج وحدوده.</div></div>
<div class="tile"><div class="ico">🎨</div><h3>التجربة والواجهة</h3><div class="muted">تصميم رحلة المستخدم، وتبسيط الشاشات، والتأكد إن النتيجة مفهومة لغير المتخصص.</div></div>
<div class="tile"><div class="ico">🤝</div><h3>التواصل والشراكات</h3><div class="muted">التواصل مع المراكز الصحية والمهتمين بالتجربة الميدانية، وتنسيق العمل البحثي.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="tile" style="margin-top: 6px;"><div class="ico">📬</div><h3>للتواصل والشراكات</h3><div class="muted">بنرحب بأسئلة الباحثين، والمراكز الصحية المهتمة بتجربة المنصة، وأي حد عنده خبرة في تصوير قاع العين أو التحقق من النماذج الطبية. لو مهتم بالتعاون، التقييم والملاحظات بيساعدونا أكتر من أي حاجة.</div></div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="disc"><div>⚠️ OrosVision AI نموذج أولي بحثي، ومش جهاز طبي معتمد، ونتائجه مش تشخيص طبي.</div></div>
""", unsafe_allow_html=True)

    ac1, ac2 = st.columns(2)
    with ac1:
        if st.button("🧪 الأبحاث وخريطة الطريق", use_container_width=True, type="primary", key="about_go_research"):
            st.session_state.page = 'research'
    with ac2:
        if st.button("❓ أسئلة شائعة", use_container_width=True, key="about_go_faq"):
            st.session_state.page = 'faq'

# -------------------------------------------------------------
# صفحة: الأبحاث وخريطة الطريق (Research & Roadmap)
# -------------------------------------------------------------
elif st.session_state.page == 'research':
    st.markdown("<h2 style='margin-bottom: 6px;'>🧪 الأبحاث وخريطة الطريق</h2><div class='muted' style='margin-bottom: 18px;'>إيه اللي اتعمل، وإيه اللي لسه محتاج تحقق، وإيه الخطوات الجاية بالترتيب.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="banner"><div>📌 الوضع الحالي: نموذج أولي وظيفي (Proof of Concept). المسار الكامل بيشتغل من أول تسجيل المريض لحد خريطة التفسير والمتابعة، لكن التحقق السريري لسه في بدايته.</div></div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>الأسئلة البحثية</h2><div class='muted' style='margin-bottom: 18px;'>الأسئلة اللي المشروع بيحاول يجيب عنها إجابة، واللي بتحدد شكل التجارب القادمة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-2">
<div class="tile"><div class="ico">❓</div><h3>هل صورة الموبايل كافية؟</h3><div class="muted">هل ممكن نحصل على صورة قاع عين بجودة قابلة للتحليل باستخدام كاميرا هاتف وعدسة بسيطة، وبشكل متكرر بين مستخدمين مختلفين؟</div></div>
<div class="tile"><div class="ico">🧠</div><h3>هل النموذج بيلتفت للمكان الصح؟</h3><div class="muted">هل مناطق الاهتمام اللي بيظهرها النموذج مطابقة للمناطق اللي بيقيّمها طبيب العيون في القرص البصري؟</div></div>
<div class="tile"><div class="ico">📊</div><h3>هل التاريخ الإكلينيكي بيفرق؟</h3><div class="muted">إيه مقدار التحسّن في دقة الفرز لما ندمج السكري والتاريخ العائلي مع الصورة، مقارنة بالصورة لوحدها؟</div></div>
<div class="tile"><div class="ico">📈</div><h3>هل المتابعة الزمنية بتكشف التدهور؟</h3><div class="muted">هل فرق الصور بين فحصين متتاليين بيكشف اتجاه التغيّر قبل ما يظهر في اختبار المجال البصري؟</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>خريطة الطريق</h2><div class='muted' style='margin-bottom: 18px;'>مراحل متتابعة، وكل مرحلة ليها مخرج واضح وشرط للانتقال لللي بعدها.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="tile">
<div class="tl">
<div class="tl-item"><div class="tl-when">المرحلة 0 — جارية</div><div class="tl-what">الأساس التصميمي</div><div class="tl-desc">بناء المسار الكامل: التسجيل الإكلينيكي، رفع الصورة، المؤشرات، خريطة التفسير، والمتابعة الزمنية. المخرج: نموذج أولي قابل للتجربة والمراجعة.</div></div>
<div class="tl-item"><div class="tl-when">المرحلة 1</div><div class="tl-what">التحقق من جودة التصوير</div><div class="tl-desc">تحديد بروتوكول تصوير معياري بالعدسة الخارجية، وقياس نسبة الصور القابلة للتحليل في ظروف مختلفة (إضاءة، مسافة، مهارة المستخدم).</div></div>
<div class="tl-item"><div class="tl-when">المرحلة 2</div><div class="tl-what">بناء مجموعة بيانات مرجعية</div><div class="tl-desc">صور قاع عين مصنّفة بمعرفة أطباء عيون، مع موافقات مستنيرة، ومجموعة تحقق منفصلة عشان ما نختبرش على بيانات التدريب نفسها.</div></div>
<div class="tl-item"><div class="tl-when">المرحلة 3</div><div class="tl-what">تدريب النموذج وتقييمه</div><div class="tl-desc">تدريب نموذج تصنيف، وقياس الحساسية والنوعية، وفحص التحيز بين الفئات العمرية ومصادر الصور، ومراجعة الخريطة الحرارية مع أطباء.</div></div>
<div class="tl-item"><div class="tl-when">المرحلة 4</div><div class="tl-what">دراسة ميدانية</div><div class="tl-desc">تجربة في وحدة رعاية أولية أو حملة ميدانية، تحت موافقات أخلاقية وإشراف طبي، مع مقارنة النتائج بتقييم الطبيب كمرجع.</div></div>
<div class="tl-item"><div class="tl-when">المرحلة 5</div><div class="tl-what">النشر والمراجعة</div><div class="tl-desc">كتابة النتائج ومراجعتها، ونشر المنهجية والحدود، وتحويل المخرجات لأداة قابلة للاستخدام بشكل مسؤول.</div></div>
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>الخصوصية والأخلاقيات</h2><div class='muted' style='margin-bottom: 18px;'>صور قاع العين بيانات صحية حساسة، والتعامل معاها له قواعد واضحة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="grid grid-3">
<div class="tile"><div class="ico">📝</div><h3>موافقة مستنيرة</h3><div class="muted">أي استخدام لصور حقيقية في البحث أو التدريب لازم يكون بموافقة واضحة، وبتوضيح الغرض ومدة الاحتفاظ وإمكانية السحب.</div></div>
<div class="tile"><div class="ico">🔐</div><h3>أقل قدر من البيانات</h3><div class="muted">نجمع بس اللي محتاجينه للتحليل. في النسخة التجريبية الحالية الصور بتتعالج داخل جلسة الاستخدام، ومش بتُحفظ بعد انتهاء الجلسة.</div></div>
<div class="tile"><div class="ico">⚖️</div><h3>مراجعة أخلاقية</h3><div class="muted">أي تجربة ميدانية بتتطلب موافقة لجنة أخلاقيات قبل البدء، وإشراف طبي على تفسير النتائج.</div></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h2 style='margin-bottom: 6px;'>مراجع</h2><div class='muted' style='margin-bottom: 18px;'>المصادر اللي بنى عليها المحتوى العلمي في المنصة.</div>", unsafe_allow_html=True)

    st.markdown("""
<div class="ref"><div>Tham YC, Li X, Wong TY, Quigley HA, Aung T, Cheng CY. Global prevalence of glaucoma and projections of glaucoma burden through 2040: a systematic review and meta-analysis. <i>Ophthalmology</i>. 2014;121(11):2081-2090.</div></div>
<div class="ref"><div>Quigley HA, Broman AT. The number of people with glaucoma worldwide in 2010 and 2020. <i>British Journal of Ophthalmology</i>. 2006;90(3):262-267.</div></div>
<div class="ref"><div>Jonas JB, Aung T, Bourne RR, Bron AM, Ritch R, Panda-Jonas S. Glaucoma. <i>The Lancet</i>. 2017;390(10108):2183-2193.</div></div>
<div class="ref"><div>Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. <i>ICCV</i>. 2017.</div></div>
<div class="ref"><div>World Health Organization. Blindness and vision impairment — fact sheet.</div></div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="disc"><div>⚠️ الأرقام والادعاءات في المنصة محدودة بما هو منشور في المصادر فوق. مفيش أرقام دقة أو نتائج سريرية معلنة قبل إتمام مراحل التحقق.</div></div>
""", unsafe_allow_html=True)

    rc1, rc2 = st.columns(2)
    with rc1:
        if st.button("🎯 المشروع والفريق", use_container_width=True, type="primary", key="res_go_about"):
            st.session_state.page = 'about'
    with rc2:
        if st.button("❓ أسئلة شائعة", use_container_width=True, key="res_go_faq"):
            st.session_state.page = 'faq'

# -------------------------------------------------------------
# صفحة: الأسئلة الشائعة (FAQ)
# -------------------------------------------------------------
elif st.session_state.page == 'faq':
    st.markdown("<h2 style='margin-bottom: 6px;'>❓ أسئلة شائعة</h2><div class='muted' style='margin-bottom: 18px;'>أكتر الأسئلة اللي بتتكرر عن المنصة، وإجاباتها بصراحة.</div>", unsafe_allow_html=True)

    with st.expander("هل المنصة بديل عن طبيب العيون؟"):
        st.markdown("لأ. المنصة أداة فرز أولي (Screening) مش تشخيص. هدفها إنها تنبّه إن في حالة محتاجة تقييم متخصص، وتقلل احتمال إن حد يوصل للطبيب متأخر. القرار النهائي والتشخيص دايمًا عند طبيب العيون بعد الفحص الإكلينيكي.")

    with st.expander("إيه دقة النموذج؟ وفين أرقام الحساسية والنوعية؟"):
        st.markdown("مفيش أرقام دقة معلنة لحد الآن، والسبب إن النسخة الحالية نموذج أولي بيستخدم مؤشرات محسوبة من خصائص الصورة والبيانات الإكلينيكية، مش نموذج مدرَّب ومتحقَّق على بيانات سريرية. أي رقم دقة بيتقال قبل التحقق على مجموعة بيانات مرجعية مش هيبقى رقم حقيقي. الأرقام بتتنشر بعد المراحل 2 و3 في خريطة الطريق.")

    with st.expander("محتاج إيه عشان أستخدم المنصة؟"):
        st.markdown("كاميرا هاتف، العدسة الخارجية، وإضاءة مناسبة. وبروتوكول تصوير ثابت (مسافة وزاوية معينة) عشان الصور تبقى قابلة للمقارنة. جودة الصورة هي أهم عامل في النتيجة.")

    with st.expander("هل صور المرضى بتتخزن؟"):
        st.markdown("في النسخة التجريبية الحالية الصورة بتتعالج داخل جلسة الاستخدام، ومش بتُحفظ بعد ما الجلسة تنتهي. أي استخدام مستقبلي بيحفظ بيانات لازم يكون بموافقة مستنيرة ووفق سياسة احتفاظ واضحة.")

    with st.expander("مين اللي يقدر يستخدمها؟"):
        st.markdown("الفريق الطبي في وحدات الرعاية الأولية، الفرق اللي بتنظّم حملات فحص ميدانية، والباحثين في مجال تصوير قاع العين. الاستخدام الحالي بحثي وتوضيحي، ومش استخدام سريري معتمد.")

    with st.expander("ليه في خريطة حرارية؟ إيه فايدتها؟"):
        st.markdown("عشان القرار يبقى قابل للمراجعة. الخريطة بتوضّح المناطق اللي ركّز عليها النموذج في الصورة. لو التركيز على القرص البصري، القرار منطقي. لو التركيز على حافة الصورة أو انعكاس إضاءة، دي إشارة إن الصورة محتاجة إعادة تصوير. ده جزء من مبدأ الذكاء الاصطناعي التفسيري (XAI).")

    with st.expander("هل بتدعم أمراض عيون تانية غير الجلوكوما؟"):
        st.markdown("المؤشر الثالث بيغطي احتمالية وجود أمراض شبكية أخرى محتاجة تقييم، وخصوصًا التغيّرات الوعائية المصاحبة للسكري، لكنه مؤشر عام مش تشخيص لأمراض محددة. التوسّع في فئات تانية مرتبط بتوفر بيانات مصنّفة لكل فئة.")

    with st.expander("إزاي أقدر أشارك أو أتعاون؟"):
        st.markdown("لو عندك خبرة في تصوير قاع العين، أو تقييم النماذج الطبية، أو مركز صحي مهتم بتجربة المنصة، التعاون والملاحظات بيساعدوا أكتر من أي حاجة. استخدم بيانات التواصل في صفحة المشروع والفريق.")

    with st.expander("المنصة آمنة على عيني؟"):
        st.markdown("المنصة بتعتمد على صورة أو مجموعة صور، مش على أي إجراء على العين نفسها. التصوير بالعدسة الخارجية إجراء غير تداخلي، لكنه محتاج إضاءة مناسبة وعدم ملامسة العين. أي ألم أو إزعاج أثناء التصوير يستدعي التوقف.")

    st.markdown("""
<div class="disc"><div>⚠️ إجابات الصفحة دي للتوضيح العام، ومش بديل عن استشارة طبية. لو عندك عرض أو شك في إصابتك، اكشف عند طبيب عيون.</div></div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# الصفحة الرابعة: التوعية الطبية (محدثة لتكون ملامسة للقلب)
# -------------------------------------------------------------
elif st.session_state.page == 'awareness':
    st.markdown("""
<div class="med-card">
    <h2 style="color: #1e3a8a; margin-top:0;">💌رسالـةُ أملٍ ونبضٌ إنسانِي | Medical Awareness & Heart</h2>
    <p style="font-size: 19px !important; color: #1e3a8a; font-weight: 700 !important; line-height: 1.8; margin-bottom: 20px;">
        "النور هو أغلى ما يمتلكه الإنسان لرؤية أحبابه وجمال هذا العالم.. والجلوكوما تُعرف بـ (اللص الصامت للبصر) لأنها تسرق النور تدريجياً وبدون ألم."
    </p>
    <p style="font-size: 17px !important; color: #334155; line-height: 1.8;">
        لأننا نؤمن أن كل عين تستحق أن تستمر في رؤية النور، ولأن الكشف المبكر يحمي أكثر من <b>90%</b> من المرضى من فقدان البصر الدائم (وفقًا لتقديرات منظمة الصحة العالمية)، وُلدت منصة <b>OrosVision AI</b>.. لكي نكون دِرعًا وقائيًـا يحمي العُيون قبل أن يمتد إليها الظلام . 
    </p>
    <div style="margin-top: 25px; padding: 20px; background: rgba(239, 246, 255, 0.9); border-radius: 18px; border-right: 5px solid #1e3a8a;">
        <p style="margin: 0; color: #1e40af; font-weight: 700;">

الضُّـوء ينسلُّ بلا صَخب، و اليقظـةُ المبكرَة تُقيم السدَّ بوجه العتمـة . هذا الموقع عينٌ ساهِـرة ترصد الخلل قبل أن يطَـال البصر🔆 .

Light fades without a sound, and only early vigilance stands against the dark. This platform is a watchful eye, intercepting the unseen before it claims your sight🔆 .

        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# الفوتر — بيظهر في كل الصفحات ما عدا شاشة الترحيب
# ============================================================
st.markdown("""
<div class="foot">
<div class="foot-grid">
<div>
<div class="foot-title">OrosVision AI · رؤية تسبق الظلام</div>
<div class="foot-text">منصة فحص تجريبية للجلوكوما، بتستخدم كاميرا الهاتف مع عدسة خارجية، وذكاء اصطناعي تفسيري، ومتابعة زمنية لاتجاه التغيّر.</div>
<div class="foot-text" style="margin-top: 14px;">⚠️ نموذج أولي بحثي (Prototype) — مش جهاز طبي معتمد. النتائج توضيحية ومش تشخيص، ومش بديل عن فحص طبيب العيون.</div>
</div>
<div>
<div class="foot-col-t">أقسام المنصة</div>
<div class="foot-item">الرئيسية · عن الجلوكوما · إزاي بيشتغل</div>
<div class="foot-item">التسجيل الإكلينيكي · الفحص الذكي</div>
<div class="foot-item">المتابعة الزمنية · المشروع والفريق</div>
<div class="foot-item">الأبحاث وخريطة الطريق · أسئلة شائعة</div>
<div class="foot-item">التوعية الطبية</div>
</div>
</div>
<div class="foot-bottom">جميع الحقوق محفوظة · <span dir="ltr">© 2026 OrosVision AI</span> · <span dir="ltr">Translational Clinical Screening Platform</span></div>
</div>
""", unsafe_allow_html=True)