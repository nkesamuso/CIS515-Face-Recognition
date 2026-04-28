"""
FaceID System — Streamlit Interface (Phase 1 + 2)
Run with: streamlit run app.py
"""

import io
import os
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from detector import DetectorConfig, FaceDetector
from identity import IdentityConfig, IdentityMatcher, IdentityRecord

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FaceID System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

:root {
    --bg: #0a0c10; --surface: #111318; --border: #1e2330;
    --accent: #00e5a0; --accent2: #00b4d8; --warn: #ff6b6b;
    --text: #e2e8f0; --muted: #64748b;
}
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
.stApp { background-color: var(--bg) !important; }
.hero { padding: 2.5rem 0 1.5rem; border-bottom: 1px solid var(--border); margin-bottom: 2rem; }
.hero h1 { font-family: 'Space Mono', monospace; font-size: 2.2rem; color: var(--accent); margin: 0; }
.hero p  { color: var(--muted); font-size: 0.9rem; margin-top: 0.4rem; }
.badge {
    display: inline-block; background: rgba(0,229,160,0.1);
    border: 1px solid var(--accent); color: var(--accent);
    font-family: 'Space Mono', monospace; font-size: 0.7rem;
    padding: 2px 10px; border-radius: 20px; margin-left: 10px; vertical-align: middle;
}
.phase-badge {
    display: inline-block; background: rgba(0,180,216,0.1);
    border: 1px solid var(--accent2); color: var(--accent2);
    font-family: 'Space Mono', monospace; font-size: 0.7rem;
    padding: 2px 10px; border-radius: 20px; margin-left: 6px; vertical-align: middle;
}
[data-testid="stSidebar"] { background-color: var(--surface) !important; border-right: 1px solid var(--border) !important; }
[data-testid="stSidebar"] * { color: var(--text) !important; }
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.metric-card { flex: 1; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.2rem; text-align: center; }
.metric-card .value { font-family: 'Space Mono', monospace; font-size: 2rem; font-weight: 700; color: var(--accent); }
.metric-card .label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-top: 4px; }
.panel-title {
    font-family: 'Space Mono', monospace; font-size: 0.78rem; color: var(--accent2);
    text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 1rem;
    display: flex; align-items: center; gap: 8px;
}
.panel-title::before { content:''; display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--accent2); }
.face-item {
    display: flex; align-items: center; gap: 12px;
    padding: 10px 14px; margin-bottom: 8px;
    border-radius: 8px; font-size: 0.88rem;
}
.face-item.known   { background: rgba(0,229,160,0.07); border: 1px solid rgba(0,229,160,0.2); }
.face-item.unknown { background: rgba(255,107,107,0.07); border: 1px solid rgba(255,107,107,0.2); }
.face-index {
    font-family: 'Space Mono', monospace; font-size: 0.72rem;
    background: var(--accent); color: #000; border-radius: 50%;
    width: 24px; height: 24px; display: flex; align-items: center;
    justify-content: center; font-weight: 700; flex-shrink: 0;
}
.face-index.unknown { background: var(--warn); }
.name-tag { font-weight: 600; font-size: 0.95rem; }
.name-tag.known   { color: var(--accent); }
.name-tag.unknown { color: var(--warn); }
.conf-wrap { flex:1; min-width: 90px; }
.conf-label { font-size: 0.72rem; color: var(--muted); margin-bottom: 3px; }
.conf-bar { height: 5px; background: var(--border); border-radius: 3px; overflow: hidden; }
.conf-fill-known   { height:100%; background: linear-gradient(90deg, var(--accent2), var(--accent)); border-radius:3px; }
.conf-fill-unknown { height:100%; background: var(--warn); border-radius:3px; opacity:0.5; }
.enroll-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center;
}
.enroll-name { font-family: 'Space Mono', monospace; font-size: 0.9rem; color: var(--accent); }
.enroll-count { font-size: 0.78rem; color: var(--muted); }
.stButton > button {
    background: var(--accent) !important; color: #000 !important;
    font-family: 'Space Mono', monospace !important; font-weight: 700 !important;
    border: none !important; border-radius: 8px !important;
    padding: 0.55rem 1.4rem !important; font-size: 0.82rem !important;
    letter-spacing: 0.05em !important;
}
.stButton > button:hover { background: #00c987 !important; box-shadow: 0 4px 16px rgba(0,229,160,0.25) !important; }
.stTabs [data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 10px !important; border: 1px solid var(--border) !important; padding: 4px !important; }
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; font-family: 'Space Mono', monospace !important; font-size: 0.78rem !important; border-radius: 7px !important; }
.stTabs [aria-selected="true"] { background: var(--accent) !important; color: #000 !important; }
.stImage img { border-radius: 10px; border: 1px solid var(--border); }
div[data-testid="stMarkdownContainer"] p { color: var(--text); }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def render_face_list(detections):
    html = ""
    for det in detections:
        known = det.is_identified()
        cls = "known" if known else "unknown"
        fill_cls = "conf-fill-known" if known else "conf-fill-unknown"
        pct = int(det.confidence * 100)
        html += f"""
        <div class="face-item {cls}">
            <div class="face-index {'' if known else 'unknown'}">{det.index + 1}</div>
            <div style="flex:1">
                <div class="name-tag {cls}">{det.name}</div>
                <div style="font-size:0.76rem;color:#64748b;margin-top:2px">
                    {det.width}×{det.height}px &nbsp;|&nbsp; box ({det.x1},{det.y1})
                </div>
            </div>
            <div class="conf-wrap">
                <div class="conf-label">Match: {pct}%</div>
                <div class="conf-bar"><div class="{fill_cls}" style="width:{pct}%"></div></div>
            </div>
        </div>"""
    return html


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    api_key = st.text_input("Roboflow API Key", value=os.environ.get("ROBOFLOW_API_KEY", ""), type="password")
    model_id = st.text_input("Model ID", value="YOUR_WORKSPACE/YOUR_PROJECT/1")
    confidence = st.slider("Detection Confidence", 0.1, 1.0, 0.50, 0.05)
    match_threshold = st.slider("Identity Match Threshold", 0.4, 1.0, 0.72, 0.01,
                                 help="Higher = stricter matching. Lower = more lenient.")

    st.markdown("---")
    st.markdown("### 📋 Pipeline Status")
    phases = [
        ("✅", "Phase 1", "Face Detection"),
        ("✅", "Phase 2", "Identity Matching"),
        ("⏳", "Phase 3", "Full UI + Enroll"),
    ]
    for icon, phase, label in phases:
        color = "#00e5a0" if icon == "✅" else "#374151"
        st.markdown(
            f'<div style="display:flex;gap:8px;margin-bottom:6px;align-items:center">'
            f'<span>{icon}</span>'
            f'<span style="font-family:Space Mono;font-size:0.73rem;color:{color}">{phase}: {label}</span>'
            f'</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("FaceID System v0.2 · Phase 1 + 2")


# ── Init models ───────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <h1>FACEID SYSTEM <span class="badge">PHASE 1+2</span></h1>
    <p>Roboflow detection · FaceNet identity matching · Name tagging</p>
</div>
""", unsafe_allow_html=True)

if not api_key:
    st.warning("⚠️ Enter your Roboflow API Key in the sidebar to begin.")
    st.stop()

@st.cache_resource
def load_models(api_key, model_id, match_threshold):
    det_config = DetectorConfig(api_key=api_key, model_id=model_id)
    id_config = IdentityConfig(match_threshold=match_threshold)
    detector = FaceDetector(det_config)
    matcher = IdentityMatcher(id_config)
    return detector, matcher

with st.spinner("Loading models..."):
    detector, matcher = load_models(api_key, model_id, match_threshold)


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_image, tab_cam, tab_enroll = st.tabs(["📁  Image Upload", "📷  Webcam", "👤  Enrollment DB"])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Image Upload
# ════════════════════════════════════════════════════════════════════════════
with tab_image:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.markdown('<div class="panel-title">Input Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop image", type=["jpg","jpeg","png","bmp","webp"], label_visibility="collapsed")
        if uploaded:
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption="Original")
            run_btn = st.button("🔍  Detect + Identify", key="run_image")

    with col_out:
        if uploaded and st.session_state.get("run_image"):
            with st.spinner("Running pipeline..."):
                try:
                    bgr = pil_to_bgr(pil_img)

                    # Phase 1
                    detections = detector.detect(bgr)

                    # Phase 2
                    if detections and matcher.db:
                        crops = detector.crop_faces(bgr, detections)
                        detections = matcher.identify_detections(bgr, detections, crops)
                    elif not matcher.db:
                        st.warning("Identity database is empty — showing detection only. Go to **Enrollment DB** tab to enroll people.")

                    annotated = detector.draw(bgr, detections)
                    st.session_state["last_pipeline_result"] = (bgr_to_pil(annotated), detections)
                except Exception as e:
                    st.error(f"Pipeline error: {e}")

        if st.session_state.get("last_pipeline_result"):
            annotated_pil, detections = st.session_state["last_pipeline_result"]
            st.markdown('<div class="panel-title">Result</div>', unsafe_allow_html=True)
            st.image(annotated_pil)

            identified = sum(1 for d in detections if d.is_identified())
            unknown = len(detections) - identified

            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-card"><div class="value">{len(detections)}</div><div class="label">Faces</div></div>
                <div class="metric-card"><div class="value" style="color:var(--accent)">{identified}</div><div class="label">Identified</div></div>
                <div class="metric-card"><div class="value" style="color:var(--warn)">{unknown}</div><div class="label">Unknown</div></div>
            </div>
            """, unsafe_allow_html=True)

            if detections:
                st.markdown('<div class="panel-title">Identities</div>', unsafe_allow_html=True)
                st.markdown(render_face_list(detections), unsafe_allow_html=True)

            buf = io.BytesIO()
            annotated_pil.save(buf, format="PNG")
            st.download_button("⬇️  Download Result", buf.getvalue(), "identified.png", "image/png")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Webcam
# ════════════════════════════════════════════════════════════════════════════
with tab_cam:
    cam_l, cam_r = st.columns([1, 1], gap="large")

    with cam_l:
        st.markdown('<div class="panel-title">Capture Frame</div>', unsafe_allow_html=True)
        cam_img = st.camera_input("Take photo", label_visibility="collapsed")

    with cam_r:
        if cam_img:
            with st.spinner("Running pipeline..."):
                try:
                    pil_cam = Image.open(cam_img)
                    bgr_cam = pil_to_bgr(pil_cam)

                    detections = detector.detect(bgr_cam)
                    if detections and matcher.db:
                        crops = detector.crop_faces(bgr_cam, detections)
                        detections = matcher.identify_detections(bgr_cam, detections, crops)

                    annotated_cam = bgr_to_pil(detector.draw(bgr_cam, detections))
                    identified = sum(1 for d in detections if d.is_identified())
                    unknown = len(detections) - identified

                    st.markdown('<div class="panel-title">Result</div>', unsafe_allow_html=True)
                    st.image(annotated_cam)

                    st.markdown(f"""
                    <div class="metric-row">
                        <div class="metric-card"><div class="value">{len(detections)}</div><div class="label">Faces</div></div>
                        <div class="metric-card"><div class="value" style="color:var(--accent)">{identified}</div><div class="label">Identified</div></div>
                        <div class="metric-card"><div class="value" style="color:var(--warn)">{unknown}</div><div class="label">Unknown</div></div>
                    </div>
                    """, unsafe_allow_html=True)

                    if detections:
                        st.markdown('<div class="panel-title">Identities</div>', unsafe_allow_html=True)
                        st.markdown(render_face_list(detections), unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Pipeline error: {e}")
        else:
            st.markdown("""
            <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                        height:280px;border:1px dashed #1e2330;border-radius:14px;color:#374151;">
                <div style="font-size:2.5rem">📷</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.78rem;margin-top:10px">
                    Capture a frame to begin
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Enrollment DB
# ════════════════════════════════════════════════════════════════════════════
with tab_enroll:
    st.markdown('<div class="panel-title">Enrollment Database</div>', unsafe_allow_html=True)

    enroll_col, info_col = st.columns([1, 1], gap="large")

    with enroll_col:
        if matcher.db:
            st.markdown(f"**{len(matcher.db)} person(s) enrolled:**")
            for name, record in matcher.db.items():
                st.markdown(f"""
                <div class="enroll-card">
                    <div>
                        <div class="enroll-name">{name}</div>
                        <div class="enroll-count">{record.image_count} enrollment image(s)</div>
                    </div>
                    <div style="font-size:1.4rem">✅</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No identities enrolled yet. Run enrollment from the command line first.")

        st.markdown("---")
        if st.button("🔄  Reload Database"):
            matcher._load_db()
            st.success("Database reloaded!")
            st.rerun()

    with info_col:
        st.markdown("""
        <div style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.4rem;">
            <div class="panel-title">How to Enroll</div>
            <p style="font-size:0.88rem;color:#94a3b8;line-height:1.7">
                1. Organise photos into folders:<br>
                <code style="color:var(--accent)">known_faces/YourName/photo1.jpg</code><br><br>
                2. Run enrollment from terminal:<br>
                <code style="color:var(--accent)">python identity.py enroll</code><br><br>
                3. Click <strong>Reload Database</strong> above.<br><br>
                4. The system will now recognise enrolled faces automatically.
            </p>
            <div style="margin-top:1rem;padding:0.8rem;background:rgba(0,229,160,0.06);border-radius:8px;
                        border:1px solid rgba(0,229,160,0.15);font-size:0.8rem;color:#64748b">
                💡 Use at least 5–10 varied photos per person for best accuracy.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="display:flex;justify-content:space-between;color:#374151;
            font-size:0.75rem;font-family:'Space Mono',monospace;padding:0.5rem 0">
    <span>FACEID SYSTEM · Phase 1+2 · Detection + Identity</span>
    <span>Next → Phase 3: Video + Enrollment UI</span>
</div>
""", unsafe_allow_html=True)
