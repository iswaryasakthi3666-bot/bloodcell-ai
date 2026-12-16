"""
BloodCell AI - Intelligent Blood Cell Detection System
Streamlit front-end. All image processing lives in processing.py (OpenCV).
"""

import io
import json
import os
from dataclasses import astuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from processing import (
    ALLOWED_EXTENSIONS,
    CELL_TYPES,
    DetectionResult,
    ImageError,
    Settings,
    load_image,
    run_pipeline,
    to_png_bytes,
)

st.set_page_config(
    page_title="BloodCell AI | Intelligent Blood Cell Detection",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#59171B"
BLUE = "#7A2A30"
CYAN = "#FED7B8"
CYAN_SOFT = "#FFF1E5"
INK = "#3A1013"
MUTED = "#8A5A5C"

DEFAULTS = {
    "min_area": 150,
    "max_area": 20000,
    "blur_kernel": 5,
    "morph_kernel": 3,
    "morph_iterations": 2,
    "auto_polarity": True,
    "box_thickness": 2,
    "split_touching": True,
    "split_sensitivity": 0.6,
    "merge_ratio": 0.65,
    "classify": True,
}

RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bccd_test_new.json")
BASELINE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bccd_test_baseline.json")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Playfair+Display:wght@700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Poppins', sans-serif; color: {INK}; }}
h1, h2, h3, .hero h1, .section-title {{ font-family: 'Playfair Display', serif !important; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1200px; }}
footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] * {{ color: {NAVY}; }}

@keyframes fadeUp {{ from {{opacity:0; transform: translateY(12px);}} to {{opacity:1; transform: none;}} }}
@keyframes pulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(254,215,184,.55);}} 50% {{ box-shadow: 0 0 0 10px rgba(254,215,184,0);}} }}

.hero {{
  background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 60%, #A04650 100%);
  border-radius: 24px; padding: 3rem 2.2rem; color: #fff; position: relative; overflow: hidden;
  animation: fadeUp .6s ease both;
}}
.hero:after {{
  content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
  background: radial-gradient(circle, rgba(254,215,184,.35), rgba(254,215,184,0) 70%);
}}
.hero .badge {{
  display:inline-flex; align-items:center; gap:.5rem; background: rgba(254,215,184,.15);
  border:1px solid rgba(254,215,184,.4); color:{CYAN}; padding:.3rem .8rem; border-radius:999px;
  font-size:.78rem; font-weight:600; letter-spacing:.06em;
}}
.hero h1 {{ font-size: clamp(2.2rem, 6vw, 3.6rem); font-weight: 800; letter-spacing:.04em; margin:.9rem 0 .3rem; color:#fff; }}
.hero h1 span {{ color:{CYAN}; }}
.hero .tag {{ font-size: clamp(1rem, 2.4vw, 1.3rem); color:{CYAN}; font-weight:600; margin-bottom:1rem; }}
.hero p {{ max-width: 680px; color:#F6DCC6; line-height:1.65; font-size:1.02rem; position:relative; z-index:1; }}

.card {{
  background:#fff; border:1px solid #F0DCCB; border-radius:18px; padding:1.3rem 1.3rem;
  box-shadow: 0 6px 22px rgba(89,23,27,.06); height:100%;
  transition: transform .25s ease, box-shadow .25s ease; animation: fadeUp .6s ease both;
}}
.card:hover {{ transform: translateY(-4px); box-shadow: 0 12px 30px rgba(89,23,27,.12); }}
.card h4 {{ margin:.6rem 0 .35rem; color:{NAVY}; font-size:1.05rem; font-weight:700; }}
.card p {{ margin:0; color:{MUTED}; font-size:.93rem; line-height:1.55; }}
.icon {{
  width:44px; height:44px; border-radius:12px; background:{CYAN_SOFT}; display:flex;
  align-items:center; justify-content:center;
}}
.icon svg {{ width:24px; height:24px; stroke:{NAVY}; fill:none; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }}

.section-title {{ font-size:1.6rem; font-weight:800; color:{NAVY}; margin:2.2rem 0 .3rem; }}
.section-sub {{ color:{MUTED}; margin-bottom:1.1rem; }}

.flow {{ display:flex; flex-wrap:wrap; gap:.6rem; align-items:stretch; }}
.step {{
  flex:1 1 130px; background:#fff; border:1px solid #EBCDB5; border-radius:14px; padding:.9rem .8rem;
  text-align:center; position:relative; transition: transform .2s ease, border-color .2s ease;
}}
.step:hover {{ transform: translateY(-3px); border-color:{CYAN}; }}
.step .n {{
  width:28px; height:28px; border-radius:50%; background:{NAVY}; color:#fff; font-weight:700; font-size:.82rem;
  display:inline-flex; align-items:center; justify-content:center; margin-bottom:.4rem;
}}
.step .t {{ font-weight:600; font-size:.88rem; color:{NAVY}; }}
.step:not(:last-child):after {{ content:"→"; position:absolute; right:-.62rem; top:50%; transform:translateY(-50%); color:#B8706F; font-weight:700; }}
@media (max-width: 700px) {{ .step:not(:last-child):after {{ content:"↓"; right:50%; top:auto; bottom:-.95rem; transform:translateX(50%); }} .step {{ flex-basis:100%; }} }}

.chip {{
  display:inline-block; background:{CYAN_SOFT}; color:{NAVY}; border:1px solid #F3C9A6;
  padding:.45rem .9rem; border-radius:999px; font-weight:600; font-size:.9rem; margin:.25rem .25rem .25rem 0;
}}

.metric {{
  background: linear-gradient(135deg, {NAVY}, {BLUE}); color:#fff; border-radius:18px; padding:1.1rem 1.2rem;
}}
.metric .lbl {{ font-size:.78rem; color:{CYAN}; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
.metric .val {{ font-size:2rem; font-weight:800; line-height:1.2; }}
.metric .sub {{ font-size:.8rem; color:#EBC9B0; }}
.status-ok {{ display:inline-flex; align-items:center; gap:.45rem; }}
.dot {{ width:10px; height:10px; border-radius:50%; background:#3DDC97; animation:pulse 1.8s infinite; display:inline-block; }}

.notice {{
  background:#FFF8E6; border:1px solid #F5DFA2; border-radius:14px; padding:.9rem 1.1rem;
  color:#6B5310; font-size:.9rem; line-height:1.55;
}}
.footer {{
  margin-top:3rem; background:{NAVY}; color:#F6DCC6; border-radius:20px; padding:1.8rem 1.6rem; text-align:center;
}}
.footer b {{ color:#fff; font-size:1.05rem; }}
.footer .q {{ color:{CYAN}; font-style:italic; margin:.3rem 0 1rem; }}
.footer .disc {{ font-size:.82rem; color:#E3B999; max-width:760px; margin:0 auto; line-height:1.6; }}

section[data-testid="stSidebar"] {{ background:#FBE3CF; border-right:1px solid #F0C9A8; }}
.stButton>button, .stDownloadButton>button {{
  border-radius:12px; font-weight:600; padding:.55rem 1.2rem; border:1px solid {NAVY};
  transition: all .2s ease;
}}
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] {{ background:{NAVY}; color:#fff; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ transform: translateY(-1px); box-shadow:0 6px 16px rgba(89,23,27,.18); }}
.stTabs [data-baseweb="tab-list"] {{ gap:.25rem; flex-wrap:wrap; }}
.stTabs [data-baseweb="tab"] {{ border-radius:10px 10px 0 0; font-weight:600; padding:.55rem 1rem; }}
</style>
"""

ICONS = {
    "drop": '<svg viewBox="0 0 24 24"><path d="M12 3s6 6.2 6 10.5A6 6 0 0 1 6 13.5C6 9.2 12 3 12 3z"/></svg>',
    "scope": '<svg viewBox="0 0 24 24"><path d="M9 3l4 2-3 6-4-2z"/><path d="M11 9a5 5 0 0 1 6 7"/><path d="M5 21h13"/><path d="M8 17h5"/></svg>',
    "layers": '<svg viewBox="0 0 24 24"><path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/></svg>',
    "chart": '<svg viewBox="0 0 24 24"><path d="M4 20V4"/><path d="M4 20h16"/><path d="M8 16v-4M12 16V8M16 16v-6"/></svg>',
    "pulse": '<svg viewBox="0 0 24 24"><path d="M3 12h4l2-6 4 12 2-6h6"/></svg>',
    "shield": '<svg viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6z"/><path d="M9 12l2 2 4-4"/></svg>',
    "upload": '<svg viewBox="0 0 24 24"><path d="M12 16V5"/><path d="M7 9l5-5 5 5"/><path d="M4 19h16"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/></svg>',
}


def card(icon: str, title: str, body: str) -> str:
    return f'<div class="card"><div class="icon">{ICONS[icon]}</div><h4>{title}</h4><p>{body}</p></div>'


def flow(steps) -> str:
    items = "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div></div>'
                    for i, t in enumerate(steps, 1))
    return f'<div class="flow">{items}</div>'


# Version-proof helpers: newer Streamlit replaced use_container_width with width="stretch".
def show_img(target, image, caption=None):
    try:
        return target.image(image, caption=caption, width="stretch")
    except Exception:
        return target.image(image, caption=caption, use_container_width=True)


def stretch_button(target, label, **kw):
    try:
        return target.button(label, width="stretch", **kw)
    except TypeError:
        return target.button(label, use_container_width=True, **kw)


def stretch_download(target, label, **kw):
    try:
        return target.download_button(label, width="stretch", **kw)
    except TypeError:
        return target.download_button(label, use_container_width=True, **kw)


# --------------------------------------------------------------------------- #
# State helpers
# --------------------------------------------------------------------------- #
PAGES = ["🏠 Home", "🔬 Analyze", "📘 About", "🧭 Methodology", "🧰 Tech & Future"]


def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("page", "🏠 Home")


def reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def go_to(page: str):
    # Safe: this runs as a button callback, BEFORE the sidebar radio is drawn.
    st.session_state["page"] = page


def clear_image():
    st.session_state["uploader_key"] += 1


def current_settings() -> Settings:
    ss = st.session_state
    return Settings(
        min_area=ss["min_area"],
        max_area=ss["max_area"],
        blur_kernel=ss["blur_kernel"],
        morph_kernel=ss["morph_kernel"],
        morph_iterations=ss["morph_iterations"],
        auto_polarity=ss["auto_polarity"],
        box_thickness=ss["box_thickness"],
        split_touching=ss["split_touching"],
        split_sensitivity=ss["split_sensitivity"],
        merge_ratio=ss["merge_ratio"],
        classify=ss["classify"],
    )


# --------------------------------------------------------------------------- #
# Matplotlib figures
# --------------------------------------------------------------------------- #
def pipeline_figure(r: DetectionResult) -> bytes:
    """Five-panel summary figure (PNG bytes) rendered with Matplotlib."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4))
    panels = [
        ("Original", r.original_rgb, None),
        ("Grayscale", r.gray, "gray"),
        ("Noise-Reduced", r.blurred, "gray"),
        ("Segmented Binary", r.binary_clean, "gray"),
        (f"Detected Objects: {r.count}", r.annotated_rgb, None),
    ]
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=13, color=NAVY, fontweight="bold")
        ax.axis("off")
    fig.suptitle("BloodCell AI - Image Processing Pipeline (educational use only)", color=NAVY, fontsize=14)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def area_histogram(r: DetectionResult):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(r.areas, bins=min(20, max(5, len(r.areas) // 2)), color="#7A2A30", edgecolor="white")
    ax.set_xlabel("Object area (pixels)")
    ax.set_ylabel("Number of objects")
    ax.set_title("Detected object area distribution", color=NAVY, fontsize=11, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Cached processing (real OpenCV run, cached by input + settings)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def cached_pipeline(rgb_bytes: bytes, shape: tuple, settings_tuple: tuple) -> DetectionResult:
    rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(shape)
    return run_pipeline(rgb, Settings(*settings_tuple))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar_settings():
    with st.sidebar:
        st.markdown("### ⚙️ Detection Settings")
        st.caption("Adjust values - results update automatically when an image is loaded.")

        st.markdown("**Object size filter**")
        st.number_input("Minimum object area (px)", 0, 1_000_000, key="min_area", step=25,
                        help="Contours smaller than this are ignored as noise or debris.")
        st.number_input("Maximum object area (px)", 1, 5_000_000, key="max_area", step=500,
                        help="Contours larger than this (e.g. big clumps) are ignored.")

        st.markdown("**Image processing controls**")
        st.slider("Gaussian blur kernel", 1, 15, key="blur_kernel", step=2,
                  help="Larger kernel = stronger smoothing (must be odd).")
        st.slider("Morphological kernel", 1, 15, key="morph_kernel", step=2,
                  help="Structuring element size for opening.")
        st.slider("Opening iterations", 1, 6, key="morph_iterations")
        st.slider("Bounding box thickness", 1, 6, key="box_thickness")
        st.markdown("**Overlap splitting &amp; cell types**")
        st.toggle("Split touching cells (watershed)", key="split_touching",
                  help="Separates cells that touch or overlap using a distance-transform watershed.")
        st.slider("Split sensitivity", 0.3, 1.5, key="split_sensitivity", step=0.1,
                  help="Lower = more splits. Higher = only clearly separate cells are split.")
        st.slider("Merge threshold", 0.4, 0.95, key="merge_ratio", step=0.05,
                  help="Two touching pieces are merged back into one cell when the neck between them is at "
                       "least this fraction of the smaller cell's radius. Lower = fewer splits.")
        st.toggle("Classify RBC / WBC / platelets", key="classify",
                  help="Colour (purple vs pink) and relative size decide the cell type.")
        st.toggle("Auto-correct mask polarity", key="auto_polarity",
                  help="Inverts the Otsu mask if the background was selected instead of the cells.")

        if st.session_state["min_area"] >= st.session_state["max_area"]:
            st.warning("Minimum area must be smaller than maximum area.")

        stretch_button(st, "↺ Reset settings", on_click=reset_settings)
        st.divider()
        st.caption("Educational demonstration only. Not for diagnosis.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home():
    st.markdown(
        """
<div class="hero">
<span class="badge">BIOMEDICAL ENGINEERING PROJECT</span>
<h1>BLOODCELL <span>AI</span></h1>
<div class="tag">Intelligent Blood Cell Detection &amp; Digital Image Analysis.</div>
<p>BloodCell AI is an educational biomedical image-processing platform designed to analyze microscopic blood smear images using computer vision techniques.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, _ = st.columns([1, 1, 2])
    stretch_button(c1, "Get Started", type="primary", on_click=go_to, args=("🔬 Analyze",))
    stretch_button(c2, "Upload Image", on_click=go_to, args=("🔬 Analyze",))

    st.markdown('<div class="section-title">Project Overview</div>'
                '<div class="section-sub">A hands-on demonstration of classical digital image processing in microscopy.</div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.markdown(card("scope", "Microscopic Image Input",
                    "Upload a blood smear micrograph and inspect its properties such as resolution and colour content."), unsafe_allow_html=True)
    b.markdown(card("layers", "Real OpenCV Processing",
                    "Every result comes from genuine grayscale, blur, Otsu, morphology and contour operations on your image."), unsafe_allow_html=True)
    c.markdown(card("chart", "Transparent Results",
                    "View every intermediate stage and an approximate count of detected cell-like objects."), unsafe_allow_html=True)

    st.markdown('<div class="section-title">How It Works</div>', unsafe_allow_html=True)
    d, e, f = st.columns(3)
    d.markdown(card("upload", "1 · Upload", "Choose a JPG, JPEG or PNG blood smear image. Preview it and check its dimensions."), unsafe_allow_html=True)
    e.markdown(card("cpu", "2 · Process", "The app converts, smooths, segments and cleans the image, then finds object contours."), unsafe_allow_html=True)
    f.markdown(card("drop", "3 · Review", "Green bounding boxes mark detected objects. Tune the area thresholds and rerun instantly."), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Technology Used</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<span class="chip">{t}</span>' for t in
                        ["Python", "OpenCV", "NumPy", "Streamlit", "Matplotlib", "Pillow"]),
                unsafe_allow_html=True)


def page_analyze():
    st.markdown('<div class="section-title" style="margin-top:.5rem">Image Upload &amp; Analysis</div>'
                '<div class="section-sub">Upload a microscopic blood smear image. Use the sidebar to tune detection.</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload blood smear image (JPG, JPEG, PNG)",
        type=list(ALLOWED_EXTENSIONS),
        key=f"uploader_{st.session_state['uploader_key']}",
    )

    if uploaded is None:
        st.markdown('<div class="notice">No image uploaded yet. Upload an image to begin. '
                    'Best results come from clear smears where cells are darker than the background.</div>',
                    unsafe_allow_html=True)
        return

    # ---- validation -------------------------------------------------------
    try:
        rgb = load_image(uploaded.getvalue(), uploaded.name)
    except ImageError as exc:
        st.error(f"❌ {exc}")
        st.button("Remove file", on_click=clear_image)
        return

    h, w = rgb.shape[:2]

    st.markdown("#### Original image preview")
    p1, p2 = st.columns([3, 1])
    with p1:
        show_img(st, rgb, caption=uploaded.name)
    with p2:
        st.markdown(f'<div class="metric"><div class="lbl">Image dimensions</div>'
                    f'<div class="val">{w} × {h}</div><div class="sub">width × height (pixels)</div></div>',
                    unsafe_allow_html=True)
        st.write("")
        stretch_button(st, "🗑 Remove / replace image", on_click=clear_image)

    s = current_settings()
    if s.min_area >= s.max_area:
        st.error("Minimum object area must be smaller than maximum object area. Adjust the sidebar settings.")
        return

    run = st.button("▶ Process image", type="primary")
    # Processing is deterministic and cached, so it re-runs whenever settings change
    # after the first press.
    key = (f"processed_{uploaded.file_id}" if hasattr(uploaded, "file_id")
           else f"processed_{uploaded.name}_{uploaded.size}")
    if run:
        st.session_state[key] = True
    if not st.session_state.get(key):
        st.info("Press **Process image** to run the pipeline.")
        return

    with st.spinner("Running OpenCV pipeline..."):
        settings_tuple = astuple(s)
        result = cached_pipeline(np.ascontiguousarray(rgb).tobytes(), rgb.shape, settings_tuple)

    render_results(result, uploaded.name)


def render_results(r: DetectionResult, name: str):
    st.markdown('<div class="section-title">Detection Results Dashboard</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="metric"><div class="lbl">Estimated objects</div><div class="val">{r.count}</div>'
                f'<div class="sub">cell-like objects (approx.)</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric"><div class="lbl">Original size</div>'
                f'<div class="val">{r.original_size[0]}×{r.original_size[1]}</div><div class="sub">pixels</div></div>',
                unsafe_allow_html=True)
    m3.markdown(f'<div class="metric"><div class="lbl">Otsu threshold</div><div class="val">{r.otsu_threshold:.0f}</div>'
                f'<div class="sub">{r.contours_found} contours before filtering</div></div>', unsafe_allow_html=True)
    m4.markdown('<div class="metric"><div class="lbl">Status</div>'
                '<div class="val status-ok" style="font-size:1.25rem;margin-top:.5rem"><span class="dot"></span>Complete</div>'
                '<div class="sub">processing finished</div></div>', unsafe_allow_html=True)

    if r.labels and st.session_state.get("classify", True):
        ct = r.counts_by_type
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric"><div class="lbl">Red blood cells</div><div class="val">{ct["RBC"]}</div>'
                    f'<div class="sub">green boxes</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric"><div class="lbl">White blood cells</div><div class="val">{ct["WBC"]}</div>'
                    f'<div class="sub">orange boxes</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric"><div class="lbl">Platelets</div><div class="val">{ct["Platelet"]}</div>'
                    f'<div class="sub">blue boxes (least reliable)</div></div>', unsafe_allow_html=True)
        st.write("")
    if r.objects_split:
        st.caption(f"Watershed separated touching cells: {r.objects_split} extra object(s) found compared with plain thresholding.")

    if r.processed_size != r.original_size:
        st.caption(f"Large image downscaled to {r.processed_size[0]}×{r.processed_size[1]} for processing; "
                   f"area thresholds apply to the processed size.")
    if r.polarity_inverted:
        st.caption("Mask polarity was auto-corrected (background was selected by Otsu, so the mask was inverted).")
    if r.count == 0:
        st.warning("No objects matched the current area range. Try lowering the minimum area or raising the maximum area.")

    st.write("")
    t1, t2, t3 = st.columns(3)
    show_img(t1, r.original_rgb, "1 · Original Blood Smear Image")
    show_img(t2, r.gray, "2 · Grayscale Image")
    show_img(t3, r.blurred, "3 · Noise-Reduced Image (Gaussian blur)")

    t4, t5 = st.columns(2)
    show_img(t4, r.binary_clean, "4 · Segmented Binary Image (Otsu + morphology)")
    show_img(t5, r.annotated_rgb, f"5 · Detected Objects: {r.count}")

    if len(r.areas) > 0:
        st.markdown("#### Object area distribution")
        hc1, hc2 = st.columns([3, 2])
        with hc1:
            fig = area_histogram(r)
            st.pyplot(fig)
            plt.close(fig)
        with hc2:
            areas = np.asarray(r.areas, dtype=float)
            st.markdown(
                f'<div class="metric"><div class="lbl">Area statistics</div>'
                f'<div class="sub" style="font-size:.95rem;line-height:1.8">'
                f'Mean: <b>{areas.mean():.0f}</b> px<br>'
                f'Median: <b>{np.median(areas):.0f}</b> px<br>'
                f'Min: <b>{areas.min():.0f}</b> px<br>'
                f'Max: <b>{areas.max():.0f}</b> px</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("#### Download results")
    safe_name = name.rsplit(".", 1)[0]
    d1, d2, _ = st.columns([1, 1, 2])
    stretch_download(d1, "⬇ Annotated image (PNG)", data=to_png_bytes(r.annotated_rgb),
                     file_name=f"{safe_name}_annotated.png", mime="image/png")
    stretch_download(d2, "⬇ Pipeline figure (PNG)", data=pipeline_figure(r),
                     file_name=f"{safe_name}_pipeline.png", mime="image/png")

    st.markdown('<div class="notice" style="margin-top:1rem">The object count is an <b>approximation</b>. '
                'Touching or overlapping cells may be counted as one object. '
                'This tool is for education only and must not be used for diagnosis.</div>',
                unsafe_allow_html=True)


def _load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def about_accuracy():
    """Measured accuracy on the public BCCD test split (numbers come from results/*.json)."""
    new, base = _load_json(RESULTS_FILE), _load_json(BASELINE_FILE)
    st.markdown('<div class="section-title">Measured Accuracy</div>', unsafe_allow_html=True)
    if not new:
        st.info("Run `python evaluate_bccd.py` to generate accuracy results.")
        return
    s = new["summary"]
    st.markdown(
        f'<div class="section-sub">Evaluated on the <b>BCCD</b> public dataset, held-out test split '
        f'(<b>{s["images"]}</b> smear images with expert-drawn boxes). Settings were tuned on a separate split. '
        f'A detection counts as correct when its box overlaps a ground-truth box of the same cell type with IoU ≥ 0.5.</div>',
        unsafe_allow_html=True)

    rows = ["| Cell type | True count | Counted | Correctly matched | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for t, label in zip(CELL_TYPES, ["Red blood cells", "White blood cells", "Platelets"]):
        v = s[t]
        rows.append(f"| {label} | {v['true_total']} | {v['pred_total']} | **{v['matched']}** | "
                    f"{v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |")
    st.markdown("\n".join(rows))

    rbc, wbc, plt_ = s["RBC"], s["WBC"], s["Platelet"]
    st.markdown(
        f"**Counted {wbc['matched']} of {wbc['true_total']} white cells correctly** and "
        f"{rbc['matched']} of {rbc['true_total']} red cells (the app reports {rbc['pred_total']} red cells in total, "
        f"so crowded clumps still cause errors). For red-cell counts, the app was within 10% of the true count on "
        f"{s['rbc_images_within_10pct']*100:.0f}% of images (median error {s['rbc_median_pct_error']:.0f}%). "
        f"Platelet detection is weak ({plt_['matched']} of {plt_['true_total']})."
    )
    if base:
        b = base["summary"]
        st.caption(f"For comparison, the original pipeline (thresholding only, no watershed, no cell types) matched "
                   f"{b['RBC']['matched']} red cells (F1 {b['RBC']['f1']:.2f}, median error {b['rbc_median_pct_error']:.0f}%) "
                   f"and could not identify white cells or platelets.")
    st.caption("Reproduce with `python evaluate_bccd.py --bccd BCCD_Dataset/BCCD --split test`. "
               "Educational demonstration only; not clinically validated.")


def page_about():
    st.markdown('<div class="section-title" style="margin-top:.5rem">About the Project</div>'
                '<div class="section-sub">Why BloodCell AI exists and what it can (and cannot) do.</div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.markdown(card("scope", "Objective",
                    "Demonstrate how classical digital image processing can detect and count cell-like objects in microscopic blood smear images."), unsafe_allow_html=True)
    b.markdown(card("pulse", "Biomedical Relevance",
                    "Blood smear analysis is a core laboratory technique. Automating parts of it shows how engineering supports healthcare."), unsafe_allow_html=True)
    c.markdown(card("shield", "Educational Use Only",
                    "This is a learning project. It is not a medical device and must never be used for diagnosis or treatment decisions."), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Features</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<span class="chip">{t}</span>' for t in [
        "Image upload & validation", "Grayscale conversion", "Gaussian noise reduction",
        "Otsu thresholding", "Morphological cleaning", "Contour detection",
        "Watershed overlap splitting", "RBC / WBC / platelet counts",
        "Bounding boxes", "Area statistics", "PNG downloads"]),
        unsafe_allow_html=True)

    about_accuracy()

    st.markdown('<div class="section-title">Limitations</div>', unsafe_allow_html=True)
    st.markdown(
        "- Heavily overlapping cell clumps are only partly separated, so RBC counts are often off.\n"
        "- Cell types are assigned by simple colour and size rules, not a trained model; platelets are the least reliable.\n"
        "- Results depend on image quality, staining and lighting.\n"
        "- Counts are approximate and not clinically validated."
    )


def page_methodology():
    st.markdown('<div class="section-title" style="margin-top:.5rem">Methodology</div>'
                '<div class="section-sub">The image-processing pipeline used by BloodCell AI.</div>',
                unsafe_allow_html=True)
    st.markdown(flow(["Upload", "Grayscale", "Gaussian Blur", "Otsu Threshold",
                      "Morphology", "Contours", "Filter & Count", "Annotate"]),
                unsafe_allow_html=True)
    st.write("")

    tabs = st.tabs(["Grayscale", "Gaussian Blur", "Otsu", "Morphology", "Contours"])
    with tabs[0]:
        st.markdown("**Grayscale conversion** reduces the colour image to a single intensity channel, "
                    "which simplifies segmentation and lowers computation.")
    with tabs[1]:
        st.markdown("**Gaussian blur** smooths the image to suppress sensor noise and tiny speckles "
                    "so they are not mistaken for cells. A larger kernel means stronger smoothing.")
    with tabs[2]:
        st.markdown("**Otsu thresholding** automatically picks the intensity threshold that best separates "
                    "cells from background by minimising within-class variance. If the background is "
                    "selected instead of the cells, the mask polarity is inverted automatically.")
    with tabs[3]:
        st.markdown("**Morphological opening** (erosion then dilation) removes small white specks and "
                    "separates lightly touching objects in the binary mask.")
    with tabs[4]:
        st.markdown("**Contour detection** finds the outline of each connected white region. "
                    "Contours outside the minimum/maximum area range are discarded, and the rest are "
                    "counted and drawn with bounding boxes.")


def page_tech():
    st.markdown('<div class="section-title" style="margin-top:.5rem">Technology &amp; Future Scope</div>'
                '<div class="section-sub">What the project is built with and where it can go next.</div>',
                unsafe_allow_html=True)
    st.markdown("".join(f'<span class="chip">{t}</span>' for t in
                        ["Python", "OpenCV", "NumPy", "Streamlit", "Matplotlib", "Pillow"]),
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">Future Scope</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.markdown(card("cpu", "Deep Learning",
                    "Train CNN / YOLO models to detect and classify RBC, WBC and platelets."), unsafe_allow_html=True)
    b.markdown(card("layers", "Stronger Overlap Handling",
                    "Watershed is implemented but crowded clumps still fail. Next: learned segmentation (e.g. U-Net / YOLO)."), unsafe_allow_html=True)
    c.markdown(card("chart", "Reports & Datasets",
                    "Export CSV / PDF reports and validate on more public blood smear datasets."), unsafe_allow_html=True)


def footer():
    st.markdown(
        '<div class="footer"><b>🩸 BloodCell AI</b>'
        '<div class="q">Seeing the unseen, one cell at a time.</div>'
        '<div class="disc">Disclaimer: This is an educational biomedical engineering project. '
        'It is not a medical device and must not be used for diagnosis, treatment or any clinical decision.</div></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()

    with st.sidebar:
        st.markdown("## 🩸 BloodCell AI")
        st.caption("Biomedical Engineering Project")
        st.radio("Navigation", PAGES, key="page")  # key only: no index=, no manual assignment

    sidebar_settings()

    page = st.session_state["page"]
    if page == "🏠 Home":
        page_home()
    elif page == "🔬 Analyze":
        page_analyze()
    elif page == "📘 About":
        page_about()
    elif page == "🧭 Methodology":
        page_methodology()
    elif page == "🧰 Tech & Future":
        page_tech()

    footer()


main()
