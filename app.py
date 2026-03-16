
import streamlit as st
import json
from datetime import datetime
from PIL import Image

from utils.model         import predict, GRADE_INFO
from utils.image_quality import check_image_quality, preprocess_pipeline
from utils.gradcam       import generate_gradcam
from utils.database      import (save_screening, save_verification,
                                  get_patient_history, export_training_data)
from utils.voice         import get_audio_bytes, get_message_text
from utils.pdf_report    import generate_referral_pdf

st.set_page_config(
    page_title="VisionGuard AI", page_icon="👁",
    layout="wide", initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap');
*, *::before, *::after { box-sizing: border-box; }
.stApp { background:#040810; color:#e2e8f0; font-family:'Space Grotesk',sans-serif; }
.block-container { padding:0 !important; max-width:100% !important; }
[data-testid="stHeader"] { display:none !important; }
[data-testid="stHeader"] { display:none !important; }
[data-testid="collapsedControl"] { display:none; }

/* Animated bg */
.bg-grid {
    position:fixed; top:0; left:0; width:100%; height:100%; z-index:0; pointer-events:none;
    background-image: linear-gradient(rgba(0,194,184,.04) 1px,transparent 1px),
                      linear-gradient(90deg,rgba(0,194,184,.04) 1px,transparent 1px);
    background-size:60px 60px;
}
.orb { position:fixed; border-radius:50%; filter:blur(80px); pointer-events:none; z-index:0; animation:orb-float 8s ease-in-out infinite; }
.orb-1 { width:400px;height:400px;background:rgba(0,194,184,.08);top:-100px;right:-100px; }
.orb-2 { width:300px;height:300px;background:rgba(99,102,241,.06);bottom:100px;left:-80px;animation-delay:3s; }
@keyframes orb-float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-30px)} }
@keyframes fade-up   { from{opacity:0;transform:translateY(20px)} to{opacity:1;transform:translateY(0)} }
@keyframes pulse     { 0%,100%{opacity:1} 50%{opacity:.3} }

/* Navbar */
.navbar {
    display:flex; align-items:center; justify-content:space-between;
    padding:16px 40px; background:rgba(4,8,16,.85);
    backdrop-filter:blur(20px); border-bottom:1px solid rgba(0,194,184,.15);
    position:sticky; top:0; z-index:100;
}
.nav-brand { display:flex; align-items:center; gap:10px; }
.nav-icon { width:36px;height:36px;background:linear-gradient(135deg,#00c2b8,#0d9488);border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:18px; }
.nav-name { font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:800;color:#fff; }
.nav-name span { color:#00c2b8; }
.nav-badge { background:rgba(0,194,184,.1);border:1px solid rgba(0,194,184,.3);color:#00c2b8;font-size:10px;font-weight:600;padding:3px 10px;border-radius:20px;letter-spacing:1px; }
.nav-safety { font-size:10px;color:#f59e0b;background:rgba(245,158,11,.1);border:1px solid rgba(245,158,11,.2);padding:4px 12px;border-radius:20px;font-family:monospace; }

/* Safety bar */
.safety-bar { background:rgba(28,26,5,.9);border:1px solid rgba(202,138,4,.3);border-radius:8px;padding:8px 16px;font-size:11px;color:#fbbf24;text-align:center;font-family:monospace;margin:12px 40px; }

/* Hero */
.hero { min-height:88vh;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:60px 20px; }
.hero-tag { display:inline-flex;align-items:center;gap:8px;background:rgba(0,194,184,.08);border:1px solid rgba(0,194,184,.2);color:#00c2b8;font-size:12px;font-weight:600;padding:6px 16px;border-radius:30px;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:28px;animation:fade-up .6s ease both; }
.hero-tag::before { content:"●";font-size:8px;animation:pulse 2s infinite; }
.hero-title { font-family:'Syne',sans-serif;font-size:clamp(2.8rem,7vw,5.5rem);font-weight:800;line-height:1.05;color:#fff;letter-spacing:-2px;margin-bottom:20px;animation:fade-up .6s ease .1s both; }
.hero-title .accent { color:#00c2b8; }
.hero-sub { font-size:clamp(1rem,2vw,1.2rem);color:#94a3b8;max-width:580px;line-height:1.7;margin-bottom:40px;animation:fade-up .6s ease .2s both; }
.stats-strip { display:flex;justify-content:center;gap:60px;flex-wrap:wrap;margin-top:60px;padding-top:40px;border-top:1px solid rgba(255,255,255,.05);animation:fade-up .6s ease .5s both; }
.stat-num { font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;color:#00c2b8;letter-spacing:-1px; }
.stat-label { font-size:.8rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-top:4px; }

/* Sections */
.section { padding:80px 40px;max-width:1200px;margin:0 auto; }
.section-tag { font-size:11px;color:#00c2b8;font-weight:700;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px; }
.section-title { font-family:'Syne',sans-serif;font-size:clamp(1.8rem,4vw,2.8rem);font-weight:800;color:#fff;letter-spacing:-1px;margin-bottom:16px; }
.section-sub { font-size:1rem;color:#64748b;max-width:500px;line-height:1.7; }

/* Feature cards */
.features-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px;margin-top:50px; }
.feature-card { background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:16px;padding:28px;transition:all .3s;position:relative;overflow:hidden; }
.feature-card::before { content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#00c2b8,transparent);opacity:0;transition:opacity .3s; }
.feature-card:hover { border-color:rgba(0,194,184,.25);transform:translateY(-4px);background:rgba(0,194,184,.04); }
.feature-card:hover::before { opacity:1; }
.feature-icon { width:48px;height:48px;background:rgba(0,194,184,.1);border:1px solid rgba(0,194,184,.2);border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:22px;margin-bottom:18px; }
.feature-title { font-weight:700;font-size:1rem;color:#fff;margin-bottom:8px; }
.feature-desc { font-size:.88rem;color:#64748b;line-height:1.6; }

/* Steps */
.steps-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0;margin-top:50px; }
.step-card { padding:30px 24px;text-align:center;border-right:1px solid rgba(255,255,255,.05); }
.step-card:last-child { border-right:none; }
.step-num { width:40px;height:40px;background:linear-gradient(135deg,#00c2b8,#0d9488);border-radius:50%;display:flex;align-items:center;justify-content:center;font-family:'Syne',sans-serif;font-weight:800;color:#fff;margin:0 auto 16px; }
.step-title { font-weight:700;color:#fff;margin-bottom:8px; }
.step-desc { font-size:.85rem;color:#64748b;line-height:1.6; }

/* Grade cards */
.grades-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-top:40px; }
.grade-card { padding:20px;border-radius:14px;border:1px solid;transition:transform .2s; }
.grade-card:hover { transform:translateY(-3px); }
.gc-0{background:rgba(34,197,94,.06);border-color:rgba(34,197,94,.2);}
.gc-1{background:rgba(59,130,246,.06);border-color:rgba(59,130,246,.2);}
.gc-2{background:rgba(234,179,8,.06);border-color:rgba(234,179,8,.2);}
.gc-3{background:rgba(249,115,22,.06);border-color:rgba(249,115,22,.2);}
.gc-4{background:rgba(239,68,68,.06);border-color:rgba(239,68,68,.2);}
.grade-big { font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800; }
.gc-0 .grade-big{color:#22c55e;}.gc-1 .grade-big{color:#3b82f6;}.gc-2 .grade-big{color:#eab308;}.gc-3 .grade-big{color:#f97316;}.gc-4 .grade-big{color:#ef4444;}
.grade-nm { font-weight:600;color:#fff;font-size:.9rem;margin:6px 0 4px; }
.grade-ac { font-size:.78rem;color:#64748b; }

/* CTA */
.cta-wrap { margin:0 40px 80px;background:linear-gradient(135deg,rgba(0,194,184,.08),rgba(13,148,136,.04));border:1px solid rgba(0,194,184,.2);border-radius:24px;padding:60px 40px;text-align:center; }
.cta-title { font-family:'Syne',sans-serif;font-size:clamp(1.8rem,4vw,2.5rem);font-weight:800;color:#fff;letter-spacing:-1px;margin-bottom:16px; }
.cta-sub { color:#64748b;margin-bottom:32px; }

/* App wrapper */
.app-wrap { padding:40px;max-width:1400px;margin:0 auto; }
.app-title { font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;color:#fff; }
.app-sub { font-size:.88rem;color:#64748b;margin-top:4px; }

/* Chips */
.chips { display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px; }
.chip { display:flex;align-items:center;gap:6px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:20px;padding:6px 14px;font-size:.82rem;color:#94a3b8; }
.dot { width:6px;height:6px;border-radius:50%; }
.dot-t{background:#00c2b8;}.dot-g{background:#22c55e;}.dot-o{background:#f97316;}

/* Metric row */
.metric-row { display:flex;gap:16px;flex-wrap:wrap;margin-bottom:24px; }
.mc { flex:1;min-width:110px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:18px 20px;text-align:center; }
.mc-val { font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#00c2b8; }
.mc-lbl { font-size:.75rem;color:#64748b;margin-top:4px;text-transform:uppercase;letter-spacing:.5px; }

/* Detail cards */
.dcard { background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:16px;padding:22px;margin-bottom:18px; }
.dcard-title { font-weight:700;color:#00c2b8;font-size:.8rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:14px; }

/* Voice card */
.vcard { background:rgba(99,102,241,.05);border:1px solid rgba(99,102,241,.2);border-radius:14px;padding:20px;margin-bottom:16px; }
.vcard-title { font-weight:700;color:#818cf8;margin-bottom:8px;font-size:.9rem; }
.vcard-text { font-size:.9rem;color:#94a3b8;line-height:1.6; }

/* Upload zone */
.upload-zone { border:2px dashed rgba(0,194,184,.3);border-radius:20px;padding:50px 40px;text-align:center;background:rgba(0,194,184,.02);margin-bottom:20px; }
.uz-icon { font-size:3rem;margin-bottom:16px; }
.uz-title { font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:800;color:#fff;margin-bottom:8px; }
.uz-sub { color:#64748b;font-size:.9rem; }

/* Streamlit overrides */
.stButton>button { background:linear-gradient(135deg,#00c2b8,#0d9488)!important;color:#fff!important;border:none!important;border-radius:10px!important;font-weight:600!important;font-family:'Space Grotesk',sans-serif!important;transition:all .2s!important;box-shadow:0 0 20px rgba(0,194,184,.2)!important; }
.stButton>button:hover { transform:translateY(-1px)!important;box-shadow:0 0 30px rgba(0,194,184,.4)!important; }
.stButton>button[kind="secondary"] { background:rgba(255,255,255,.05)!important;border:1px solid rgba(255,255,255,.1)!important;box-shadow:none!important; }
[data-testid="stFileUploader"] { background:rgba(0,194,184,.02)!important;border:2px dashed rgba(0,194,184,.25)!important;border-radius:16px!important;padding:16px!important; }
.stSelectbox>div>div,.stTextInput>div>div>input { background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.1)!important;border-radius:10px!important;color:#e2e8f0!important; }
.stProgress>div>div { background:linear-gradient(90deg,#00c2b8,#0d9488)!important;border-radius:4px!important; }
[data-testid="stMetricValue"] { color:#00c2b8!important;font-family:'Syne',sans-serif!important;font-weight:800!important; }
.stTabs [data-baseweb="tab"] { color:#64748b!important;font-family:'Space Grotesk',sans-serif!important; }
.stTabs [aria-selected="true"] { color:#00c2b8!important;border-bottom-color:#00c2b8!important; }
.stExpander { background:rgba(255,255,255,.02)!important;border:1px solid rgba(255,255,255,.07)!important;border-radius:12px!important; }

/* Mobile */
@media(max-width:768px) {
    .navbar{padding:12px 20px;} .hero{padding:40px 20px;} .stats-strip{gap:30px;} .section{padding:40px 20px;} .cta-wrap{margin:0 20px 50px;padding:30px 20px;} .app-wrap{padding:16px;} .safety-bar{margin:10px 16px;} .steps-grid{grid-template-columns:1fr;} .step-card{border-right:none;border-bottom:1px solid rgba(255,255,255,.05);}
}
</style>
<div class="bg-grid"></div>
<div class="orb orb-1"></div>
<div class="orb orb-2"></div>
""", unsafe_allow_html=True)

defaults = {
    "screen": "landing", "results": [], "selected": None,
    "language": "Tamil", "camp_name": "Rural Eye Camp",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def make_pid(i):
    return "VG-{}-{:03d}".format(datetime.now().strftime("%d%m%y"), i+1)

def grade_color(g):
    return ["#22c55e","#3b82f6","#eab308","#f97316","#ef4444"][g]

def navbar():
    st.markdown("""
    <div class="navbar">
        <div class="nav-brand">
            <div class="nav-icon">👁</div>
            <div class="nav-name">Vision<span>Guard</span> AI</div>
            <div class="nav-badge">v1.0</div>
        </div>
        <div class="nav-safety">⚕️ NON-DIAGNOSTIC SCREENING TOOL</div>
    </div>""", unsafe_allow_html=True)

def safety():
    st.markdown("""
    <div class="safety-bar">
        ⚕️ SCREENING SUPPORT TOOL — NON-DIAGNOSTIC &nbsp;|&nbsp;
        All results must be verified by a qualified ophthalmologist
    </div>""", unsafe_allow_html=True)

if st.session_state.screen == "landing":
    navbar()

    st.markdown("""
    <div style="position:relative;z-index:1;">
    <div class="hero">
        <div class="hero-tag">AI-Powered Retinal Screening</div>
        <h1 class="hero-title">See Every Patient.<br><span class="accent">Miss No One.</span></h1>
        <p class="hero-sub">
            VisionGuard AI analyses retinal fundus images in seconds, grades diabetic
            retinopathy severity, and prioritises urgent cases — so doctors focus only
            on patients who need them most.
        </p>
    </div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2,2,2])
    with c2:
        if st.button("🚀  Launch VisionGuard AI", use_container_width=True):
            st.session_state.screen = "upload"; st.rerun()

    st.markdown("""
    <div class="stats-strip">
        <div><div class="stat-num">422M</div><div class="stat-label">Diabetics Worldwide</div></div>
        <div><div class="stat-num">80%</div><div class="stat-label">Blindness Preventable</div></div>
        <div><div class="stat-num">1:20K</div><div class="stat-label">Doctor-Patient Ratio</div></div>
        <div><div class="stat-num">&lt;2s</div><div class="stat-label">Per Image Analysis</div></div>
        <div><div class="stat-num">&#8377;0</div><div class="stat-label">Deployment Cost</div></div>
    </div>

    <div class="section">
        <div class="section-tag">CAPABILITIES</div>
        <div class="section-title">Everything a rural camp needs</div>
        <p class="section-sub">Built for zero internet, low-spec devices, and field workers without medical training.</p>
        <div class="features-grid">
            <div class="feature-card"><div class="feature-icon">📁</div><div class="feature-title">Batch Upload</div><div class="feature-desc">Upload 20 fundus images at once. AI analyses all patients in seconds.</div></div>
            <div class="feature-card"><div class="feature-icon">🤖</div><div class="feature-title">AI Grading (0–4)</div><div class="feature-desc">EfficientNet-B4 classifies DR Grade 0 to 4 with confidence percentage.</div></div>
            <div class="feature-card"><div class="feature-icon">🔥</div><div class="feature-title">Grad-CAM Heatmaps</div><div class="feature-desc">Shows which retinal zones the AI focused on — red means high risk.</div></div>
            <div class="feature-card"><div class="feature-icon">🚦</div><div class="feature-title">Auto Triage Queue</div><div class="feature-desc">Urgent cases float to top. Grade 4 critical patients flagged in red immediately.</div></div>
            <div class="feature-card"><div class="feature-icon">🗣️</div><div class="feature-title">Voice in 3 Languages</div><div class="feature-desc">Speaks the result in Tamil, Hindi, or English — field workers understand instantly.</div></div>
            <div class="feature-card"><div class="feature-icon">📄</div><div class="feature-title">Referral Letters</div><div class="feature-desc">Auto-generates PDF referral letters for Grade 3+ patients.</div></div>
            <div class="feature-card"><div class="feature-icon">📡</div><div class="feature-title">100% Offline</div><div class="feature-desc">Works with zero internet. All data stored locally. Never leaves the device.</div></div>
            <div class="feature-card"><div class="feature-icon">👨‍⚕️</div><div class="feature-title">Doctor Verify</div><div class="feature-desc">One-click confirm or override. Every decision trains the AI to improve.</div></div>
        </div>
    </div>

    <div style="background:rgba(255,255,255,.01);border-top:1px solid rgba(255,255,255,.05);border-bottom:1px solid rgba(255,255,255,.05);padding:60px 40px;">
    <div style="max-width:1200px;margin:0 auto;">
        <div class="section-tag">HOW IT WORKS</div>
        <div class="section-title">From image to action in 4 steps</div>
        <div class="steps-grid">
            <div class="step-card"><div class="step-num">1</div><div class="step-title">Upload Images</div><div class="step-desc">Select all patient fundus images at once from any camera or phone.</div></div>
            <div class="step-card"><div class="step-num">2</div><div class="step-title">AI Analyses</div><div class="step-desc">Each image is quality-checked, enhanced, and graded by AI in under 2 seconds.</div></div>
            <div class="step-card"><div class="step-num">3</div><div class="step-title">Triage Dashboard</div><div class="step-desc">Patients sorted automatically — Urgent, Review, Clear. Worst cases on top.</div></div>
            <div class="step-card"><div class="step-num">4</div><div class="step-title">Doctor Verifies</div><div class="step-desc">Confirm or override AI grades. Download referral letters for urgent patients.</div></div>
        </div>
    </div>
    </div>

    <div class="section">
        <div class="section-tag">DR GRADING SCALE</div>
        <div class="section-title">5 severity levels detected</div>
        <div class="grades-grid">
            <div class="grade-card gc-0"><div class="grade-big">0</div><div class="grade-nm">No DR</div><div class="grade-ac">Check in 1 year</div></div>
            <div class="grade-card gc-1"><div class="grade-big">1</div><div class="grade-nm">Mild NPDR</div><div class="grade-ac">Annual monitoring</div></div>
            <div class="grade-card gc-2"><div class="grade-big">2</div><div class="grade-nm">Moderate NPDR</div><div class="grade-ac">Review in 3 months</div></div>
            <div class="grade-card gc-3"><div class="grade-big">3</div><div class="grade-nm">Severe NPDR</div><div class="grade-ac">Refer in 24 hours</div></div>
            <div class="grade-card gc-4"><div class="grade-big">4</div><div class="grade-nm">Proliferative DR</div><div class="grade-ac">Immediate referral</div></div>
        </div>
    </div>

    <div class="cta-wrap">
        <div class="cta-title">Ready to screen your patients?</div>
        <p class="cta-sub">Upload retinal images and get AI-powered triage in under 30 seconds.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2,2,2])
    with c2:
        if st.button("👁  Start Screening Now", use_container_width=True, key="cta_btn"):
            st.session_state.screen = "upload"; st.rerun()

    st.markdown("""
    <div style="text-align:center;padding:24px;color:#1e293b;font-size:11px;">
        ⚕️ VisionGuard AI is a screening support tool — NOT a clinical diagnostic device.
        All results must be verified by a qualified ophthalmologist.
    </div>""", unsafe_allow_html=True)

elif st.session_state.screen == "upload":
    navbar(); safety()
    st.markdown('<div class="app-wrap">', unsafe_allow_html=True)

    hc1, hc2 = st.columns([5,1])
    with hc1:
        st.markdown('<div class="app-title">📁 Batch Upload</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-sub">Select all patient fundus images at once — up to 20 images</div>', unsafe_allow_html=True)
    with hc2:
        if st.button("🏠 Home"):
            st.session_state.screen = "landing"; st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="chips">
        <div class="chip"><div class="dot dot-t"></div>&lt;2s per image</div>
        <div class="chip"><div class="dot dot-g"></div>100% offline</div>
        <div class="chip"><div class="dot dot-o"></div>Data stays on device</div>
        <div class="chip"><div class="dot dot-t"></div>JPG / PNG / TIFF</div>
    </div>""", unsafe_allow_html=True)

    with st.expander("⚙️ Camp Settings"):
        cs1, cs2 = st.columns(2)
        with cs1:
            st.session_state.camp_name = st.text_input("Camp Name", value=st.session_state.camp_name)
        with cs2:
            st.session_state.language = st.selectbox(
                "Voice Language", ["Tamil","Hindi","English"],
                index=["Tamil","Hindi","English"].index(st.session_state.language))

    uploaded_files = st.file_uploader(
        "Drop fundus images here",
        type=["jpg","jpeg","png","tif","tiff","bmp"],
        accept_multiple_files=True, label_visibility="collapsed",
    )

    if uploaded_files:
        st.success(f"✅ **{len(uploaded_files)} image(s)** ready for analysis")
        prev_cols = st.columns(min(len(uploaded_files), 6))
        for i, f in enumerate(uploaded_files[:6]):
            with prev_cols[i]:
                try:    st.image(Image.open(f), caption=f.name[:14], use_container_width=True)
                except: st.error("Invalid")

        patient_names = [f"Patient {i+1}" for i in range(len(uploaded_files))]
        with st.expander("📝 Add patient names (optional)"):
            nc = st.columns(2)
            for i, f in enumerate(uploaded_files):
                with nc[i % 2]:
                    patient_names[i] = st.text_input(f"{f.name[:20]}", value=f"Patient {i+1}", key=f"pn_{i}")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(f"🔬  Analyse {len(uploaded_files)} Patient(s)  →", use_container_width=True):
            st.session_state.results = []
            st.markdown("---")
            st.markdown("### ⚡ Analysing Retinal Images...")
            bar = st.progress(0, text="Starting...")
            for i, file in enumerate(uploaded_files):
                pid  = make_pid(i)
                name = patient_names[i]
                bar.progress((i+0.5)/len(uploaded_files), text=f"Analysing {name}...")
                try:    raw = Image.open(file).convert("RGB")
                except: continue
                qs, qm, qsc = check_image_quality(raw)
                enhanced, model_input = preprocess_pipeline(raw)
                result = predict(model_input)
                gcam   = generate_gradcam(enhanced, result["grade"])
                save_screening(patient_id=pid, name=name, filename=file.name,
                    grade=result["grade"], label=result["label"],
                    confidence=result["confidence"], urgency=result["urgency"],
                    action=result["action"])
                st.session_state.results.append({
                    "patient_id":pid,"name":name,"filename":file.name,
                    "quality_status":qs,"quality_msg":qm,"quality_score":qsc,
                    "original":raw,"enhanced":enhanced,"gradcam":gcam,
                    "verified":None,"doctor_grade":None,"doctor_note":"",
                    "timestamp":datetime.now().strftime("%H:%M:%S"), **result,
                })
                bar.progress((i+1)/len(uploaded_files), text=f"Processed {i+1}/{len(uploaded_files)}")
            st.session_state.screen = "triage"; st.rerun()
    else:
        st.markdown("""
        <div class="upload-zone">
            <div class="uz-icon">🏥</div>
            <div class="uz-title">Drop Fundus Images Here</div>
            <div class="uz-sub">Click "Browse files" above or drag & drop — select all images at once</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

elif st.session_state.screen == "triage":
    navbar(); safety()
    results  = st.session_state.results
    urgent   = [r for r in results if r["grade"] >= 3]
    review   = [r for r in results if r["grade"] in (1,2)]
    clear    = [r for r in results if r["grade"] == 0]
    low_conf = [r for r in results if r["confidence"] < 75]

    st.markdown('<div class="app-wrap">', unsafe_allow_html=True)
    hc1, hc2, hc3 = st.columns([5,1,1])
    with hc1:
        st.markdown(f'<div class="app-title">🏥 Triage Dashboard</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="app-sub">{st.session_state.camp_name} · {len(results)} patients · {datetime.now().strftime("%d %b %Y")}</div>', unsafe_allow_html=True)
    with hc2:
        if st.button("➕ New Batch", use_container_width=True):
            st.session_state.results = []; st.session_state.screen = "upload"; st.rerun()
    with hc3:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.screen = "landing"; st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    unverif = sum(1 for r in results if r["verified"] is None)
    st.markdown(f"""
    <div class="metric-row">
        <div class="mc"><div class="mc-val">{len(results)}</div><div class="mc-lbl">Total Screened</div></div>
        <div class="mc" style="border-color:rgba(239,68,68,.2)"><div class="mc-val" style="color:#ef4444">{len(urgent)}</div><div class="mc-lbl">🔴 Urgent</div></div>
        <div class="mc" style="border-color:rgba(234,179,8,.2)"><div class="mc-val" style="color:#eab308">{len(review)}</div><div class="mc-lbl">🟡 Review</div></div>
        <div class="mc" style="border-color:rgba(34,197,94,.2)"><div class="mc-val" style="color:#22c55e">{len(clear)}</div><div class="mc-lbl">🟢 Clear</div></div>
        <div class="mc"><div class="mc-val">{unverif}</div><div class="mc-lbl">⏳ Unverified</div></div>
    </div>""", unsafe_allow_html=True)

    if low_conf:
        st.error(f"⚠️ {len(low_conf)} patient(s) with low confidence — mandatory review required")

    st.markdown("<br>", unsafe_allow_html=True)

    def render_patients(plist, tab_key):
        if not plist:
            st.info("No patients in this category.")
            return
        for r in plist:
            g  = r["grade"]
            gc = grade_color(g)
            v  = r["verified"]
            c1,c2,c3,c4,c5,c6 = st.columns([0.5,2,2.5,1.2,1.2,1.4])
            with c1:
                st.markdown(f"<div style='font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:{gc};text-align:center;padding-top:6px'>{r['emoji']}</div>", unsafe_allow_html=True)
            with c2:
                st.markdown(f"**{r['name']}**"); st.caption(r["patient_id"])
            with c3:
                st.markdown(f"<span style='color:{gc};font-weight:700'>Grade {g} — {r['label']}</span>", unsafe_allow_html=True)
                st.caption(r["action"][:42])
            with c4:
                cc = "#22c55e" if r["confidence"]>=85 else "#eab308" if r["confidence"]>=70 else "#ef4444"
                st.markdown(f"<div style='color:{cc};font-weight:700;font-size:1.1rem'>{r['confidence']}%</div>", unsafe_allow_html=True)
            with c5:
                if v is True:   st.success("✅ Verified")
                elif v is False: st.error("↩ Override")
                else:            st.caption("⏳ Pending")
            with c6:
                if st.button("View & Verify →", key=f"{tab_key}_{r['patient_id']}", use_container_width=True):
                    st.session_state.selected = r["patient_id"]; st.session_state.screen = "detail"; st.rerun()
            st.divider()

    t1,t2,t3,t4 = st.tabs([f"All ({len(results)})", f"🔴 Urgent ({len(urgent)})", f"🟡 Review ({len(review)})", f"🟢 Clear ({len(clear)})"])
    with t1: render_patients(results, "all")
    with t2: render_patients(urgent, "urgent")
    with t3: render_patients(review, "review")
    with t4: render_patients(clear, "clear")

    ed = export_training_data(verified_only=True)
    if ed:
        st.markdown("---")
        ec1,ec2,ec3 = st.columns([3,2,3])
        with ec2:
            st.download_button("📥 Export Training Data", data=json.dumps(ed,indent=2),
                file_name=f"training_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif st.session_state.screen == "detail":
    navbar(); safety()
    pid = st.session_state.selected
    r   = next((x for x in st.session_state.results if x["patient_id"]==pid), None)
    if r is None:
        st.session_state.screen = "triage"; st.rerun()

    grade = r["grade"]
    info  = GRADE_INFO[grade]
    gc    = grade_color(grade)
    results  = st.session_state.results
    curr_idx = next((i for i,x in enumerate(results) if x["patient_id"]==pid), 0)

    st.markdown('<div class="app-wrap">', unsafe_allow_html=True)

    nav1,nav2,nav3,nav4 = st.columns([1,4,1,1])
    with nav1:
        if st.button("← Back"):
            st.session_state.screen = "triage"; st.rerun()
    with nav2:
        st.markdown(f'<div class="app-title">{info["emoji"]} {r["name"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="app-sub">{r["patient_id"]} · {r["filename"]} · {r["timestamp"]}</div>', unsafe_allow_html=True)
    with nav3:
        if curr_idx > 0 and st.button("← Prev", use_container_width=True):
            st.session_state.selected = results[curr_idx-1]["patient_id"]; st.rerun()
    with nav4:
        if curr_idx < len(results)-1 and st.button("Next →", use_container_width=True):
            st.session_state.selected = results[curr_idx+1]["patient_id"]; st.rerun()

    if r["quality_status"] == "FAIL":
        st.error(f"🚨 {r['quality_msg']}")
    elif r["quality_status"] == "WARN":
        st.warning(f"⚠️ {r['quality_msg']}")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown('<div class="dcard"><div class="dcard-title">🔥 Grad-CAM Explainability</div></div>', unsafe_allow_html=True)
        ic1,ic2 = st.columns(2)
        with ic1:  st.image(r["enhanced"], caption="Enhanced Fundus",    use_container_width=True)
        with ic2:  st.image(r["gradcam"],  caption="AI Focus Heatmap",   use_container_width=True)
        st.caption("🔴 Red = high risk   🔵 Blue = low risk   ⚪ Centre = optic disc")

        st.markdown("<br>", unsafe_allow_html=True)
        lang = st.session_state.language
        st.markdown(f"""
        <div class="vcard">
            <div class="vcard-title">🗣️ Voice Output — {lang}</div>
            <div class="vcard-text">{get_message_text(grade, lang)}</div>
        </div>""", unsafe_allow_html=True)
        ab = get_audio_bytes(grade, lang)
        if ab:  st.audio(ab, format="audio/mp3")
        else:   st.caption("⚠️ Run `python generate_audio.py` to enable voice")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="dcard"><div class="dcard-title">🤖 AI Explanation</div><div style="color:#94a3b8;line-height:1.7;font-size:.9rem">{r["description"]}</div></div>', unsafe_allow_html=True)

        history = get_patient_history(r["patient_id"])
        if len(history) > 1:
            with st.expander(f"📅 Past Visits ({len(history)})"):
                for visit in history:
                    gi = GRADE_INFO[visit["grade"]]
                    st.markdown(f"**{visit['camp_date']}** — {gi['emoji']} Grade {visit['grade']}: {visit['label']} ({visit['confidence']}%)")

    with right:
        st.markdown(f"""
        <div class="dcard" style="border-color:{gc}40">
            <div class="dcard-title">📋 Diagnosis</div>
            <div style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:{gc}">{info['emoji']} Grade {grade}</div>
            <div style="font-weight:700;color:#fff;margin:4px 0">{info['label']}</div>
            <div style="font-size:.85rem;color:#64748b">{info['action']}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"**Confidence: {r['confidence']}%**")
        st.progress(r["confidence"] / 100)
        if r["confidence"] < 75: st.error("⚠️ Low confidence — Mandatory review")
        if grade >= 3:            st.error(f"🚨 {info['action']}")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="dcard"><div class="dcard-title">👨‍⚕️ Doctor Verification</div></div>', unsafe_allow_html=True)

        v = r["verified"]
        if v is None:
            if st.button(f"✅  Confirm — Grade {grade} is correct", use_container_width=True, key=f"c_{pid}"):
                for res in st.session_state.results:
                    if res["patient_id"]==pid: res["verified"]=True; res["doctor_grade"]=grade
                save_verification(pid, verified=True, doctor_grade=grade)
                st.success("✅ Confirmed and saved!"); st.rerun()
            with st.expander("✏️ Override — I disagree"):
                dg = st.selectbox("Correct Grade:", [0,1,2,3,4],
                    format_func=lambda g: f"Grade {g} — {GRADE_INFO[g]['label']}",
                    index=grade, key=f"dg_{pid}")
                dn = st.text_area("Notes:", key=f"dn_{pid}")
                if st.button("💾 Save Override", key=f"so_{pid}", use_container_width=True):
                    for res in st.session_state.results:
                        if res["patient_id"]==pid:
                            res["verified"]=False; res["doctor_grade"]=dg; res["doctor_note"]=dn
                    save_verification(pid, verified=False, doctor_grade=dg, doctor_note=dn)
                    st.success("✅ Override saved!"); st.rerun()
        elif v is True:
            st.success(f"✅ Confirmed — Grade {grade} ({info['label']})")
            if st.button("↩ Re-evaluate", key=f"re_{pid}"):
                for res in st.session_state.results:
                    if res["patient_id"]==pid: res["verified"]=None
                st.rerun()
        else:
            dg = r.get("doctor_grade", grade)
            st.error(f"↩ Override: AI=Grade {grade}, Doctor=Grade {dg} ({GRADE_INFO[dg]['label']})")
            st.caption(f"Note: {r.get('doctor_note','—')}")

        if grade >= 3:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="dcard" style="border-color:rgba(239,68,68,.3)"><div class="dcard-title">📄 Referral Letter</div></div>', unsafe_allow_html=True)
            pdf = generate_referral_pdf({"name":r["name"],"patient_id":pid,"filename":r["filename"],
                "grade":grade,"label":info["label"],"confidence":r["confidence"],
                "action":info["action"],"description":r["description"],
                "camp_name":st.session_state.camp_name})
            st.download_button("📥 Download Referral PDF", data=pdf,
                file_name=f"referral_{pid}.pdf", mime="application/pdf",
                use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
