import io
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from processing import (
    ALLOWED_EXTENSIONS,
    ImageError,
    Settings,
    load_image,
    run_pipeline,
    to_png_bytes,
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="BloodCell AI",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# COLOUR PALETTE
BURGUNDY = "#59171B"
BURGUNDY_LIGHT = "#7A2A30"
PEACH = "#FED7B8"
PEACH_LIGHT = "#FFF1E5"
WHITE = "#FFFFFF"
TEXT = "#3A1013"
MUTED = "#8A5A5C"

# POPPINS + CUSTOM DESIGN
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Poppins', sans-serif !important;
}}

.stApp {{
    background: {PEACH_LIGHT};
}}

.block-container {{
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, h4, p, label {{
    font-family: 'Poppins', sans-serif !important;
}}

h1, h2, h3 {{
    color: {BURGUNDY};
}}

section[data-testid="stSidebar"] {{
    background: {PEACH};
}}

.hero {{
    background: linear-gradient(130deg, {BURGUNDY}, {BURGUNDY_LIGHT});
    padding: 3rem 2rem;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}}

.hero h1 {{
    color: white !important;
    font-size: clamp(2.2rem, 5vw, 3.5rem);
    font-weight: 800;
}}

.hero h3 {{
    color: {PEACH} !important;
    font-weight: 600;
}}

.hero p {{
    color: #FFE9D9;
    line-height: 1.8;
}}

.card {{
    background: white;
    padding: 22px;
    border: 1px solid #F0D3C0;
    border-radius: 17px;
    min-height: 145px;
    box-shadow: 0 5px 18px rgba(89,23,27,.06);
}}

.card h4 {{
    color: {BURGUNDY};
}}

.card p {{
    color: {MUTED};
    font-size: 14px;
}}

.metric {{
    background: {BURGUNDY};
    padding: 18px;
    border-radius: 15px;
    color: white;
    min-height: 100px;
}}

.metric small {{
    color: {PEACH};
}}

.metric h2 {{
    color: white !important;
    margin: 5px 0;
}}

.section-title {{
    font-size: 25px;
    font-weight: 700;
    color: {BURGUNDY};
    margin-top: 30px;
    margin-bottom: 12px;
}}

.notice {{
    background: {PEACH};
    padding: 18px;
    border-radius: 12px;
    color: {BURGUNDY};
}}

.stButton > button,
.stDownloadButton > button {{
    background: {BURGUNDY};
    color: white;
    border-radius: 10px;
    border: none;
    font-family: 'Poppins', sans-serif;
    font-weight: 600;
    min-height: 43px;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    background: {BURGUNDY_LIGHT};
    color: white;
    border: 1px solid {PEACH};
}}

[data-testid="stFileUploader"] {{
    background: white;
    border: 1px dashed {BURGUNDY};
    border-radius: 14px;
    padding: 12px;
}}

.stTabs [data-baseweb="tab"] {{
    font-family: 'Poppins', sans-serif;
    font-weight: 600;
}}

.footer {{
    background: {BURGUNDY};
    color: white;
    text-align: center;
    padding: 25px;
    border-radius: 16px;
    margin-top: 40px;
}}

.footer p {{
    color: {PEACH};
    font-size: 12px;
}}
</style>
""", unsafe_allow_html=True)


# DEFAULT SETTINGS
DEFAULTS = {
    "min_area": 150,
    "max_area": 20000,
    "blur_kernel": 5,
    "morph_kernel": 3,
    "morph_iterations": 2,
    "auto_polarity": True,
    "box_thickness": 2,
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

st.session_state.setdefault("page", "Home")
st.session_state.setdefault("result", None)
st.session_state.setdefault("result_file", None)


# NAVIGATION
PAGES = [
    "Home",
    "Analyze",
    "About Project",
    "Methodology",
    "Technology & Future Scope"
]

with st.sidebar:
    st.markdown(
        f"<h2 style='color:{BURGUNDY}'>🩸 BloodCell AI</h2>",
        unsafe_allow_html=True
    )
    st.caption("Biomedical Engineering Project")
    st.divider()

    st.radio("Navigation", PAGES, key="page")

    st.divider()
    st.markdown("### ⚙️ Detection Settings")

    st.number_input(
        "Minimum object area",
        min_value=0,
        max_value=1000000,
        step=25,
        key="min_area"
    )

    st.number_input(
        "Maximum object area",
        min_value=1,
        max_value=5000000,
        step=500,
        key="max_area"
    )

    st.slider(
        "Gaussian blur kernel",
        1, 15, step=2,
        key="blur_kernel"
    )

    st.slider(
        "Morphological kernel",
        1, 15, step=2,
        key="morph_kernel"
    )

    st.slider(
        "Morphological iterations",
        1, 6,
        key="morph_iterations"
    )

    st.slider(
        "Bounding box thickness",
        1, 6,
        key="box_thickness"
    )

    st.toggle(
        "Auto-correct mask polarity",
        key="auto_polarity"
    )

    if st.button("Reset Settings", use_container_width=True):
        for key, value in DEFAULTS.items():
            st.session_state[key] = value
        st.rerun()

    st.divider()
    st.caption("Educational use only. Not for medical diagnosis.")


# SETTINGS OBJECT
def get_settings():
    return Settings(
        min_area=st.session_state.min_area,
        max_area=st.session_state.max_area,
        blur_kernel=st.session_state.blur_kernel,
        morph_kernel=st.session_state.morph_kernel,
        morph_iterations=st.session_state.morph_iterations,
        auto_polarity=st.session_state.auto_polarity,
        box_thickness=st.session_state.box_thickness
    )


# HOMEPAGE
def home_page():

    st.markdown("""
    <div class="hero">
        <h1>BLOODCELL AI 🩸</h1>
        <h3>Intelligent Blood Cell Detection & Digital Image Analysis</h3>
        <p>
        An educational biomedical image-processing platform
        designed to analyze microscopic blood smear images
        using Python, OpenCV and computer vision techniques.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔬 Get Started", type="primary"):
        st.session_state.page = "Analyze"
        st.rerun()

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
        <h4>🔬 Image Upload</h4>
        <p>Upload and preview microscopic blood smear images.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
        <h4>⚙️ Image Processing</h4>
        <p>Apply grayscale conversion, Gaussian blur, Otsu thresholding and morphology.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
        <h4>📊 Detection Results</h4>
        <p>Visualize detected objects with green bounding boxes and estimated counts.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">How It Works</div>',
        unsafe_allow_html=True
    )

    steps = [
        "Upload Image",
        "Preprocessing",
        "Grayscale",
        "Gaussian Blur",
        "Otsu Threshold",
        "Morphology",
        "Contour Detection",
        "Object Counting"
    ]

    cols = st.columns(4)

    for i, step in enumerate(steps):
        with cols[i % 4]:
            st.markdown(
                f'<div class="card"><h4>{i+1}. {step}</h4></div>',
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Technology Used</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Python  |  OpenCV  |  NumPy  |  Streamlit  |  Matplotlib  |  Pillow"
    )


# IMAGE PROCESSING
def analyze_page():

    st.markdown(
        '<div class="section-title">Microscopic Image Analysis</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Upload Blood Smear Image",
        type=sorted(ALLOWED_EXTENSIONS),
        key="blood_upload"
    )

    if uploaded is None:
        st.info("Upload a JPG, JPEG or PNG image to begin.")
        st.session_state.result = None
        st.session_state.result_file = None
        return

    try:
        rgb = load_image(uploaded.getvalue(), uploaded.name)

    except ImageError as error:
        st.error(str(error))
        return

    height, width = rgb.shape[:2]

    a, b = st.columns([3, 1])

    with a:
        st.image(
            rgb,
            caption="Original Blood Smear Image",
            use_container_width=True
        )

    with b:
        st.markdown(
            f"""
            <div class="metric">
            <small>IMAGE DIMENSIONS</small>
            <h2>{width} × {height}</h2>
            <small>Width × Height in pixels</small>
            </div>
            """,
            unsafe_allow_html=True
        )

    current_file = uploaded.name + str(uploaded.size)

    if st.session_state.result_file != current_file:
        st.session_state.result = None
        st.session_state.result_file = current_file

    if st.session_state.min_area >= st.session_state.max_area:
        st.error("Minimum area must be smaller than maximum area.")
        return

    if st.button("▶ PROCESS IMAGE", type="primary"):
        try:
            with st.spinner("Processing image using OpenCV..."):
                result = run_pipeline(rgb, get_settings())
                st.session_state.result = result
                st.session_state.result_file = current_file

        except Exception as error:
            st.error(f"Processing failed: {error}")
            return

    result = st.session_state.result

    if result is None:
        st.info("Click Process Image to start detection.")
        return

    show_results(result)


# RESULTS DASHBOARD
def show_results(r):

    st.markdown(
        '<div class="section-title">Detection Results Dashboard</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f'<div class="metric"><small>ESTIMATED OBJECTS</small><h2>{r.count}</h2><small>Approximate</small></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="metric"><small>IMAGE SIZE</small><h2>{r.original_size[0]} × {r.original_size[1]}</h2><small>Pixels</small></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f'<div class="metric"><small>OTSU THRESHOLD</small><h2>{r.otsu_threshold:.0f}</h2><small>Intensity value</small></div>',
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            '<div class="metric"><small>STATUS</small><h2>Complete</h2><small>Processing finished</small></div>',
            unsafe_allow_html=True
        )

    if r.processed_size != r.original_size:
        st.caption(
            f"Image resized for processing: {r.processed_size[0]} × {r.processed_size[1]} pixels."
        )

    if r.count == 0:
        st.warning("No objects detected within the selected area limits. Try adjusting the settings.")

    st.markdown("### Image Processing Stages")

    t1, t2, t3 = st.columns(3)

    t1.image(r.original_rgb, caption="1. Original Image", use_container_width=True)
    t2.image(r.gray, caption="2. Grayscale Image", use_container_width=True)
    t3.image(r.blurred, caption="3. Gaussian Blur", use_container_width=True)

    t4, t5 = st.columns(2)

    t4.image(
        r.binary_clean,
        caption="4. Segmented Binary Image",
        use_container_width=True
    )

    t5.image(
        r.annotated_rgb,
        caption="5. Final Detection Image",
        use_container_width=True
    )

    st.markdown("### Detection Summary")

    st.write(f"Total detected contours before filtering: {r.contours_found}")
    st.write(f"Estimated objects after area filtering: {r.count}")
    st.write(f"Objects detected are approximate image-based objects.")

    # PIPELINE CHART
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    images = [
        (r.original_rgb, "Original", None),
        (r.gray, "Grayscale", "gray"),
        (r.blurred, "Blurred", "gray"),
        (r.binary_clean, "Segmented", "gray"),
        (r.annotated_rgb, "Detection", None)
    ]

    for ax, (img, title, cmap) in zip(axes, images):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    pipeline_bytes = buffer.getvalue()

    st.markdown("### Complete Processing Pipeline")
    st.image(pipeline_bytes, use_container_width=True)

    st.download_button(
        "⬇ Download Detection Image",
        data=to_png_bytes(r.annotated_rgb),
        file_name="BloodCell_AI_Detection.png",
        mime="image/png"
    )

    st.download_button(
        "⬇ Download Pipeline Image",
        data=pipeline_bytes,
        file_name="BloodCell_AI_Pipeline.png",
        mime="image/png"
    )

    st.warning(
        "Green boxes indicate detected image objects, not medically "
        "classified blood cells. Counts are approximate and not clinically validated."
    )


# ABOUT PROJECT
def about_page():

    st.markdown(
        '<div class="section-title">About BloodCell AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    BloodCell AI is a biomedical engineering educational project
    that demonstrates digital image processing techniques for
    microscopic blood smear image analysis.

    The system uses Python and OpenCV to preprocess images,
    perform segmentation, identify contours and estimate
    the number of visible image objects.
    """)

    st.markdown("### Project Objectives")

    objectives = [
        "Develop a basic blood image-processing application.",
        "Apply computer vision techniques.",
        "Perform image segmentation.",
        "Detect visible image objects.",
        "Estimate object count.",
        "Visualize processing results."
    ]

    for item in objectives:
        st.markdown(f"- {item}")


# METHODOLOGY
def methodology_page():

    st.markdown(
        '<div class="section-title">Project Methodology</div>',
        unsafe_allow_html=True
    )

    stages = [
        "Input Blood Smear Image",
        "Preprocessing",
        "RGB to Grayscale Conversion",
        "Gaussian Blur",
        "Otsu Thresholding",
        "Morphological Opening",
        "Contour Detection",
        "Area-Based Filtering",
        "Object Counting",
        "Final Detection Output"
    ]

    for i, stage in enumerate(stages, 1):
        st.markdown(
            f"""
            <div class="card" style="margin-bottom:10px;min-height:60px">
            <h4>{i}. {stage}</h4>
            </div>
            """,
            unsafe_allow_html=True
        )


# TECHNOLOGY AND FUTURE SCOPE
def technology_page():

    st.markdown(
        '<div class="section-title">Technology Stack</div>',
        unsafe_allow_html=True
    )

    technologies = {
        "Python": "Primary programming language.",
        "OpenCV": "Image processing and contour detection.",
        "NumPy": "Numerical and array operations.",
        "Streamlit": "Interactive web application interface.",
        "Matplotlib": "Image and graph visualization.",
        "Pillow": "Image handling support."
    }

    for name, description in technologies.items():
        st.markdown(f"**{name}** — {description}")

    st.markdown(
        '<div class="section-title">Future Scope</div>',
        unsafe_allow_html=True
    )

    future = [
        "Red blood cell classification.",
        "White blood cell classification.",
        "Platelet identification.",
        "Machine learning-based cell classification.",
        "Improved overlapping cell detection.",
        "Advanced microscopic image analysis."
    ]

    for item in future:
        st.markdown(f"- {item}")


# MAIN APPLICATION
def main():

    page = st.session_state.page

    if page == "Home":
        home_page()

    elif page == "Analyze":
        analyze_page()

    elif page == "About Project":
        about_page()

    elif page == "Methodology":
        methodology_page()

    elif page == "Technology & Future Scope":
        technology_page()

    st.markdown("""
    <div class="footer">
        <h3 style="color:white">BloodCell AI | Biomedical Engineering Project</h3>
        <p>An Educational Digital Image Processing Application.</p>
        <p>
        Disclaimer: This application is developed for educational and
        research demonstration purposes only. Detected object counts
        are approximate and are not clinically validated. This system
        must not be used for medical diagnosis or treatment decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)


main()
