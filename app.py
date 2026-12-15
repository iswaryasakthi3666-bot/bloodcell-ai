"""
BloodCell AI - Intelligent Blood Cell Detection System
Streamlit front-end. All image processing lives in processing.py (OpenCV).
"""

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from processing import (
    ALLOWED_EXTENSIONS,
    DetectionResult,
    ImageError,
    Settings,
    load_image,
    run_pipeline,
    to_png_bytes,
)

st.set_page_config(

    # -------- BLOODCELL AI CUSTOM THEME --------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif !important;
}

.stApp {
    background: #fff1e5;
    color: #59171b;
}

section[data-testid="stSidebar"] {
    background-color: #59171b;
}

section[data-testid="stSidebar"] * {
    color: #fed7b8;
    font-family: 'Poppins', sans-serif !important;
}

h1, h2, h3 {
    color: #59171b !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 700 !important;
}

.stButton > button {
    background-color: #59171b;
    color: #fed7b8;
    border-radius: 12px;
    border: 1px solid #59171b;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #78343a;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #fed7b8;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #e8bda2;
}

[data-testid="stFileUploader"] {
    background-color: #fed7b8;
    border-radius: 14px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)

# -------- END CUSTOM THEME --------
    page_title="BloodCell AI | Intelligent Blood Cell Detection",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0B2545"
BLUE = "#13315C"
CYAN = "#8EE4F5"
CYAN_SOFT = "#E6F8FC"
INK = "#1B2A41"
MUTED = "#5B6B82"

DEFAULTS = {
    "min_area": 150,
    "max_area": 20000,
    "blur_kernel": 5,
    "morph_kernel": 3,
    "morph_iterations": 2,
    "auto_polarity": True,
    "box_thickness": 2,
}

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; color: {INK}; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1200px; }}
#MainMenu, footer {{ visibility: hidden; }}

@keyframes fadeUp {{ from {{opacity:0; transform: translateY(12px);}} to {{opacity:1; transform: none;}} }}
@keyframes pulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(142,228,245,.55);}} 50% {{ box-shadow: 0 0 0 10px rgba(142,228,245,0);}} }}

.hero {{
  background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 60%, #1d4e89 100%);
  border-radius: 24px; padding: 3rem 2.2rem; color: #fff; position: relative; overflow: hidden;
  animation: fadeUp .6s ease both;
}}
.hero:after {{
  content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
  background: radial-gradient(circle, rgba(142,228,245,.35), rgba(142,228,245,0) 70%);
}}
.hero .badge {{
  display:inline-flex; align-items:center; gap:.5rem; background: rgba(142,228,245,.15);
  border:1px solid rgba(142,228,245,.4); color:{CYAN}; padding:.3rem .8rem; border-radius:999px;
  font-size:.78rem; font-weight:600; letter-spacing:.06em;
}}
.hero h1 {{ font-size: clamp(2.2rem, 6vw, 3.6rem); font-weight: 800; letter-spacing:.04em; margin:.9rem 0 .3rem; color:#fff; }}
.hero h1 span {{ color:{CYAN}; }}
.hero .tag {{ font-size: clamp(1rem, 2.4vw, 1.3rem); color:{CYAN}; font-weight:600; margin-bottom:1rem; }}
.hero p {{ max-width: 680px; color:#D5E3F2; line-height:1.65; font-size:1.02rem; position:relative; z-index:1; }}

.card {{
  background:#fff; border:1px solid #E3EDF5; border-radius:18px; padding:1.3rem 1.3rem;
  box-shadow: 0 6px 22px rgba(11,37,69,.06); height:100%;
  transition: transform .25s ease, box-shadow .25s ease; animation: fadeUp .6s ease both;
}}
.card:hover {{ transform: translateY(-4px); box-shadow: 0 12px 30px rgba(11,37,69,.12); }}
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
  flex:1 1 130px; background:#fff; border:1px solid #D6E9F2; border-radius:14px; padding:.9rem .8rem;
  text-align:center; position:relative; transition: transform .2s ease, border-color .2s ease;
}}
.step:hover {{ transform: translateY(-3px); border-color:{CYAN}; }}
.step .n {{
  width:28px; height:28px; border-radius:50%; background:{NAVY}; color:#fff; font-weight:700; font-size:.82rem;
  display:inline-flex; align-items:center; justify-content:center; margin-bottom:.4rem;
}}
.step .t {{ font-weight:600; font-size:.88rem; color:{NAVY}; }}
.step:not(:last-child):after {{ content:"→"; position:absolute; right:-.62rem; top:50%; transform:translateY(-50%); color:#6FB7CC; font-weight:700; }}
@media (max-width: 700px) {{ .step:not(:last-child):after {{ content:"↓"; right:50%; top:auto; bottom:-.95rem; transform:translateX(50%); }} .step {{ flex-basis:100%; }} }}

.chip {{
  display:inline-block; background:{CYAN_SOFT}; color:{NAVY}; border:1px solid #BFEAF3;
  padding:.45rem .9rem; border-radius:999px; font-weight:600; font-size:.9rem; margin:.25rem .25rem .25rem 0;
}}

.metric {{
  background: linear-gradient(135deg, {NAVY}, {BLUE}); color:#fff; border-radius:18px; padding:1.1rem 1.2rem;
}}
.metric .lbl {{ font-size:.78rem; color:{CYAN}; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
.metric .val {{ font-size:2rem; font-weight:800; line-height:1.2; }}
.metric .sub {{ font-size:.8rem; color:#BCD3E8; }}
.status-ok {{ display:inline-flex; align-items:center; gap:.45rem; }}
.dot {{ width:10px; height:10px; border-radius:50%; background:#3DDC97; animation:pulse 1.8s infinite; display:inline-block; }}

.notice {{
  background:#FFF8E6; border:1px solid #F5DFA2; border-radius:14px; padding:.9rem 1.1rem;
  color:#6B5310; font-size:.9rem; line-height:1.55;
}}
.footer {{
  margin-top:3rem; background:{NAVY}; color:#CFE0F1; border-radius:20px; padding:1.8rem 1.6rem; text-align:center;
}}
.footer b {{ color:#fff; font-size:1.05rem; }}
.footer .q {{ color:{CYAN}; font-style:italic; margin:.3rem 0 1rem; }}
.footer .disc {{ font-size:.82rem; color:#A9C0D8; max-width:760px; margin:0 auto; line-height:1.6; }}

section[data-testid="stSidebar"] {{ background:#F4FAFD; border-right:1px solid #DCEBF3; }}
.stButton>button, .stDownloadButton>button {{
  border-radius:12px; font-weight:600; padding:.55rem 1.2rem; border:1px solid {NAVY};
  transition: all .2s ease;
}}
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] {{ background:{NAVY}; color:#fff; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ transform: translateY(-1px); box-shadow:0 6px 16px rgba(11,37,69,.18); }}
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


# --------------------------------------------------------------------------- #
# State helpers
# --------------------------------------------------------------------------- #
def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("page", "🏠 Home")


def reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


PAGES = ["🏠 Home", "🔬 Analyze", "📘 About", "🧭 Methodology", "🧰 Tech & Future"]


def go_to(page: str):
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
    ax.hist(r.areas, bins=min(20, max(5, len(r.areas) // 2)), color="#13315C", edgecolor="white")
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
def sidebar():
    with st.sidebar:
        st.markdown(f"### ⚙️ Detection Settings")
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
        st.toggle("Auto-correct mask polarity", key="auto_polarity",
                  help="Inverts the Otsu mask if the background was selected instead of the cells.")

        if st.session_state["min_area"] >= st.session_state["max_area"]:
            st.warning("Minimum area must be smaller than maximum area.")

        st.button("↺ Reset settings", on_click=reset_settings, use_container_width=True)
        st.divider()
        st.caption("Educational demonstration only. Not for diagnosis.")


# --------------------------------------------------------------------------- #
# Pages / tabs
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
    c1.button("Get Started", type="primary", on_click=go_to, args=("🔬 Analyze",), use_container_width=True)
    c2.button("Upload Image", on_click=go_to, args=("🔬 Analyze",), use_container_width=True)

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
        st.image(rgb, use_container_width=True, caption=uploaded.name)
    with p2:
        st.markdown(f'<div class="metric"><div class="lbl">Image dimensions</div>'
                    f'<div class="val">{w} × {h}</div><div class="sub">width × height (pixels)</div></div>',
                    unsafe_allow_html=True)
        st.write("")
        st.button("🗑 Remove / replace image", on_click=clear_image, use_container_width=True)

    s = current_settings()
    if s.min_area >= s.max_area:
        st.error("Minimum object area must be smaller than maximum object area. Adjust the sidebar settings.")
        return

    run = st.button("▶ Process image", type="primary")
    # Processing is deterministic and cached, so it re-runs whenever settings change
    # after the first press.
    key = f"processed_{uploaded.file_id}" if hasattr(uploaded, "file_id") else f"processed_{uploaded.name}_{uploaded.size}"
    if run:
        st.session_state[key] = True
    if not st.session_state.get(key):
        st.info("Press **Process image** to run the pipeline.")
        return

    with st.spinner("Running OpenCV pipeline..."):
        settings_tuple = (s.min_area, s.max_area, s.blur_kernel, s.morph_kernel,
                          s.morph_iterations, s.auto_polarity, s.box_thickness)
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

    if r.processed_size != r.original_size:
        st.caption(f"Large image downscaled to {r.processed_size[0]}×{r.processed_size[1]} for processing; "
                   f"area thresholds apply to the processed size.")
    if r.polarity_inverted:
        st.caption("Mask polarity was auto-corrected (background was selected by Otsu, so the mask was inverted).")
    if r.count == 0:
        st.warning("No objects matched the current area range. Try lowering the minimum area or raising the maximum area.")

    st.write("")
    t1, t2, t3 = st.columns(3)
    t1.image(r.original_rgb, caption="1 · Original Blood Smear Image", use_container_width=True)
    t2.image(r.gray, caption="2 · Grayscale Image", use_container_width=True)
    t3.image(r.blurred, caption="3 · Noise-Reduced Image (Gaussian blur)", use_container_width=True)
    t4, t5 = st.columns(2)
    t4.image(r.binary_clean, caption="4 · Segmented Binary Image (Otsu + opening)", use_container_width=True)
    t5.image(r.annotated_rgb, caption=f"5 · Final Detection Image — {r.count} objects", use_container_width=True)

    d1, d2, _ = st.columns([1, 1, 1])
    stem = name.rsplit(".", 1)[0]
    d1.download_button("⬇ Download detection image (PNG)", to_png_bytes(r.annotated_rgb),
                       file_name=f"{stem}_bloodcell_ai_detected.png", mime="image/png", type="primary")
    d2.download_button("⬇ Download pipeline figure (PNG)", pipeline_figure(r),
                       file_name=f"{stem}_bloodcell_ai_pipeline.png", mime="image/png")

    if r.areas:
        with st.expander("Object area statistics"):
            a = np.array(r.areas)
            s1, s2, s3 = st.columns(3)
            s1.metric("Mean area (px)", f"{a.mean():.0f}")
            s2.metric("Smallest (px)", f"{a.min():.0f}")
            s3.metric("Largest (px)", f"{a.max():.0f}")
            st.pyplot(area_histogram(r))

    st.markdown('<div class="notice"><b>Important:</b> these are <b>detected image objects</b> (connected regions of similar '
                'intensity), <b>not</b> medically classified blood cells. Touching or overlapping cells may be counted as one '
                'object, and debris or stain artefacts may be counted as cells.</div>', unsafe_allow_html=True)


def page_about():
    st.markdown('<div class="section-title" style="margin-top:.5rem">About the Project</div>', unsafe_allow_html=True)
    st.write(
        "Microscopic examination of blood smears is a foundational technique in laboratory medicine. Manually "
        "counting and inspecting cells is slow and subject to observer variability. Digital image processing allows "
        "microscope images to be enhanced, segmented and quantified in a repeatable way, and it forms the basis of "
        "modern automated haematology analysers and computer-aided microscopy research."
    )
    st.write(
        "BloodCell AI demonstrates this idea with classical computer-vision methods: it separates cell-like regions from "
        "the background, removes noise, and measures each region. It is a teaching tool that shows how the first stages "
        "of a biomedical image-analysis pipeline work."
    )
    st.markdown('<div class="section-title">Project Objectives</div>', unsafe_allow_html=True)
    objs = [
        "Develop a basic blood image-processing application.",
        "Apply computer vision techniques.",
        "Perform image segmentation.",
        "Detect visible cell-like objects.",
        "Estimate object count.",
        "Visualize image-processing results.",
    ]
    cols = st.columns(2)
    for i, o in enumerate(objs):
        cols[i % 2].markdown(card("shield", f"Objective {i+1}", o), unsafe_allow_html=True)
        cols[i % 2].write("")


def page_method():
    st.markdown('<div class="section-title" style="margin-top:.5rem">Methodology</div>'
                '<div class="section-sub">The processing workflow applied to every uploaded image.</div>',
                unsafe_allow_html=True)
    steps = ["Input Blood Smear Image", "Preprocessing", "Grayscale Conversion", "Noise Reduction",
             "Image Segmentation", "Contour Detection", "Object Counting", "Final Output"]
    st.markdown('<div class="flow">' + "".join(
        f'<div class="step"><div class="n">{i+1}</div><div class="t">{t}</div></div>' for i, t in enumerate(steps)
    ) + '</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Techniques Implemented (OpenCV)</div>', unsafe_allow_html=True)
    rows = [
        ("RGB → Grayscale", "cv2.cvtColor", "Reduces the colour image to one intensity channel."),
        ("Gaussian Blur", "cv2.GaussianBlur", "Suppresses high-frequency noise before thresholding."),
        ("Otsu Thresholding", "cv2.threshold + THRESH_OTSU", "Automatically picks the threshold that best separates foreground and background."),
        ("Morphological Opening", "cv2.morphologyEx (MORPH_OPEN)", "Erosion then dilation removes small specks while preserving cell shape."),
        ("Contour Detection", "cv2.findContours", "Finds the outline of each connected region."),
        ("Area Filtering", "cv2.contourArea", "Keeps only regions within the chosen minimum/maximum area."),
        ("Bounding Boxes", "cv2.boundingRect + rectangle", "Draws green boxes around accepted objects; their number is the estimated count."),
    ]
    st.table({"Technique": [r[0] for r in rows], "OpenCV function": [r[1] for r in rows], "Purpose": [r[2] for r in rows]})


def page_tech():
    st.markdown('<div class="section-title" style="margin-top:.5rem">Technology Stack</div>', unsafe_allow_html=True)
    stack = [
        ("Python", "Primary programming language.", "cpu"),
        ("OpenCV", "Image processing and contour analysis.", "scope"),
        ("NumPy", "Numerical array operations.", "layers"),
        ("Streamlit", "Web application interface and deployment.", "pulse"),
        ("Matplotlib", "Figure and histogram visualization.", "chart"),
        ("Pillow", "Image loading, validation and EXIF handling.", "drop"),
    ]
    cols = st.columns(3)
    for i, (n, d, ic) in enumerate(stack):
        cols[i % 3].markdown(card(ic, n, d), unsafe_allow_html=True)
        cols[i % 3].write("")

    st.markdown('<div class="section-title">Future Scope</div>', unsafe_allow_html=True)
    fut = [
        "Red blood cell classification.",
        "White blood cell classification.",
        "Platelet identification.",
        "Machine learning-based cell classification.",
        "Improved overlapping cell detection.",
        "More advanced microscopic image analysis.",
    ]
    cols = st.columns(3)
    for i, f in enumerate(fut):
        cols[i % 3].markdown(card("pulse", f"Phase {i+1}", f), unsafe_allow_html=True)
        cols[i % 3].write("")


def footer():
    st.markdown(
        """
<div class="footer">
<b>BloodCell AI | Biomedical Engineering Project</b>
<div class="q">"An Educational Digital Image Processing Application."</div>
<div class="disc">This application is developed for educational and research demonstration purposes only. Detected object counts are approximate and are not clinically validated. This system must not be used for medical diagnosis or treatment decisions.</div>
</div>
""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()
    page = st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")
    st.divider()
    if page == PAGES[0]:
        page_home()
    elif page == PAGES[1]:
        page_analyze()
    elif page == PAGES[2]:
        page_about()
    elif page == PAGES[3]:
        page_method()
    else:
        page_tech()
    footer()


main()
