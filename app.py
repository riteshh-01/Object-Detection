import io
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps


# ---------------------------------------------------------------------------
# Custom Geometric Viewfinder Favicon (Matched to Orchid-Peach Theme)
# ---------------------------------------------------------------------------
def create_custom_favicon() -> Image.Image:
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        [2, 2, size - 3, size - 3],
        radius=16,
        fill=(38, 22, 48, 255),
        outline=(217, 108, 174, 240),
        width=2,
    )

    c_orchid = (244, 165, 232, 255)
    c_peach = (251, 176, 132, 255)
    w = 4

    draw.line([(15, 25), (15, 15), (25, 15)], fill=c_orchid, width=w)
    draw.line([(39, 15), (49, 15), (49, 25)], fill=c_peach, width=w)
    draw.line([(15, 39), (15, 49), (25, 49)], fill=c_peach, width=w)
    draw.line([(39, 49), (49, 49), (49, 39)], fill=c_orchid, width=w)

    draw.ellipse(
        [24, 24, 40, 40],
        fill=(224, 109, 83, 255),
        outline=(255, 245, 238, 255),
        width=2,
    )
    return img


# ---------------------------------------------------------------------------
# Page Config & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Object Detection · Vision Studio",
    page_icon=create_custom_favicon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
COCO_PATH = BASE_DIR / "coco.names"
SSD_WEIGHTS = BASE_DIR / "frozen_inference_graph.pb"
SSD_CONFIG = BASE_DIR / "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"

CONF_THRES = 0.50
NMS_THRES = 0.40

BACKEND_SSD = "SSD MobileNetV3 (CPU)"
BACKEND_YOLO = "YOLOv8m (High Accuracy)"

if "backend" not in st.session_state:
    st.session_state.backend = BACKEND_SSD


def set_backend(choice: str) -> None:
    st.session_state.backend = choice


def render_pill_button(label: str, key: str, is_active: bool, target: str) -> None:
    btn_type = "primary" if is_active else "secondary"
    try:
        st.button(
            label,
            key=key,
            type=btn_type,
            on_click=set_backend,
            args=(target,),
            width="stretch",
        )
    except TypeError:
        st.button(
            label,
            key=key,
            type=btn_type,
            on_click=set_backend,
            args=(target,),
            use_container_width=True,
        )


def show_responsive_image(img: np.ndarray, caption: str) -> None:
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


# ---------------------------------------------------------------------------
# Orchid-Peach Glassmorphism, High-Contrast Text & Animated Toggle CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --glass: rgba(255, 255, 255, 0.62);
    --glass-strong: rgba(255, 255, 255, 0.80);
    --border: rgba(255, 255, 255, 0.90);
    --text: #1a1024;
    --muted: #43324d;
    --orchid: #8c2378;
    --berry: #b83276;
    --coral: #d95b38;
}

/* Completely hide sidebar & collapse toggle */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

/* Transparent top header with dark readable icons */
header[data-testid="stHeader"] {
    background: transparent !important;
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span {
    color: #1a1024 !important;
    fill: #1a1024 !important;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}

/* Requested Background Gradient */
.stApp {
    background: linear-gradient(90deg, #F6D5F7, #FBE9D7) !important;
    background-attachment: fixed !important;
    color: var(--text) !important;
}

/* Prevent Streamlit dark theme from making default markdown/spinner text white */
[data-testid="stMarkdownContainer"] p,
[data-testid="stSpinner"] p,
[data-testid="stSpinner"] div {
    color: #1a1024;
}

.block-container {
    max-width: 1080px;
    padding-top: 2.1rem;
    padding-bottom: 3.5rem;
}

/* Animations */
@keyframes tagPopIn {
    0% {
        opacity: 0;
        transform: translateY(5px) scale(0.96);
    }
    100% {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

@keyframes softPulse {
    0%, 100% {
        transform: scale(1);
        opacity: 0.95;
    }
    50% {
        transform: scale(1.18);
        opacity: 0.55;
    }
}

@keyframes fadeLift {
    0% {
        opacity: 0;
        transform: translateY(8px);
    }
    100% {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Header */
.hero-wrap {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1.55rem;
}

.hero-brand {
    display: flex;
    align-items: center;
    gap: 0.8rem;
}

.hero-logo {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.95);
    box-shadow: 0 8px 22px rgba(90, 36, 86, 0.12);
    flex-shrink: 0;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.55rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.08;
    margin: 0;
    background: linear-gradient(95deg, #2b1038 0%, #8c2378 54%, #cf5230 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    font-size: 0.96rem;
    font-weight: 500;
    color: var(--muted) !important;
    margin: 0.5rem 0 0 0;
}

.hero-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    color: #2f143d !important;
    background: rgba(255, 255, 255, 0.74);
    border: 1px solid rgba(140, 35, 120, 0.28);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    padding: 0.44rem 0.95rem;
    border-radius: 999px;
    box-shadow: 0 4px 16px rgba(90, 36, 86, 0.08);
}

/* Frosted White Glassmorphism Cards */
.st-key-backend_card,
.st-key-workspace_card,
.st-key-results_card {
    position: relative;
    background: var(--glass) !important;
    backdrop-filter: blur(24px) saturate(165%);
    -webkit-backdrop-filter: blur(24px) saturate(165%);
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    padding: 1.1rem 1.5rem !important;
    margin-bottom: 1.2rem !important;
    box-shadow:
        0 14px 36px rgba(90, 36, 86, 0.10),
        inset 0 1px 0 rgba(255, 255, 255, 0.96) !important;
}

.st-key-backend_card::before,
.st-key-workspace_card::before {
    content: "";
    position: absolute;
    top: -1px;
    left: 12%;
    width: 36%;
    height: 1.5px;
    background: linear-gradient(90deg, transparent, #a83c94, #e06d53, transparent);
    pointer-events: none;
}

/* Backend label + animated status */
.backend-meta {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
}

.backend-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #1a1024 !important;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.backend-status {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.8rem;
    font-weight: 500;
    color: #43324d !important;
    animation: tagPopIn 0.36s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: linear-gradient(135deg, #8c2378, #d95b38);
    box-shadow: 0 0 8px rgba(140, 35, 120, 0.55);
    animation: softPulse 2.2s ease-in-out infinite;
    display: inline-block;
}

/* -----------------------------------------------------------------------
   ANIMATED SLIDING PILL TOGGLE (Full-Width, Zero Text Truncation)
   ----------------------------------------------------------------------- */
.st-key-backend_pill {
    background: rgba(43, 16, 56, 0.09) !important;
    border: 1px solid rgba(140, 35, 120, 0.20) !important;
    border-radius: 999px !important;
    padding: 5px !important;
    box-shadow: inset 0 2px 6px rgba(43, 16, 56, 0.09) !important;
}

.st-key-backend_pill [data-testid="stHorizontalBlock"] {
    position: relative !important;
    isolation: isolate !important;
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
    gap: 6px !important;
    align-items: center !important;
    width: 100% !important;
}

/* Sliding animated gradient thumb */
.st-key-backend_pill [data-testid="stHorizontalBlock"]::before {
    content: "";
    position: absolute;
    top: 0;
    bottom: 0;
    left: 0;
    width: calc(50% - 3px);
    border-radius: 999px;
    background: linear-gradient(135deg, #8c2378 0%, #d95b38 100%);
    box-shadow:
        0 6px 20px rgba(140, 35, 120, 0.34),
        0 2px 8px rgba(217, 91, 56, 0.24),
        inset 0 1px 0 rgba(255, 255, 255, 0.42);
    transform: translateX(0%);
    transition:
        transform 0.44s cubic-bezier(0.34, 1.45, 0.64, 1),
        background 0.35s ease,
        box-shadow 0.35s ease;
    z-index: 0;
    pointer-events: none;
}

/* Slide thumb smoothly to right when YOLOv8m is active */
.st-key-backend_pill [data-testid="stHorizontalBlock"]:has(.st-key-btn_yolo button[data-testid="stBaseButton-primary"])::before,
.st-key-backend_pill [data-testid="stHorizontalBlock"]:has(.st-key-btn_yolo button[kind="primary"])::before,
.st-key-backend_pill [data-testid="stHorizontalBlock"]:has([data-testid="stColumn"]:last-of-type button[data-testid="stBaseButton-primary"])::before,
.st-key-backend_pill [data-testid="stHorizontalBlock"]:has([data-testid="stColumn"]:last-of-type button[kind="primary"])::before {
    transform: translateX(calc(100% + 6px));
    background: linear-gradient(135deg, #b83276 0%, #e0653c 100%);
    box-shadow:
        0 6px 22px rgba(217, 91, 56, 0.36),
        0 2px 10px rgba(184, 50, 118, 0.28),
        inset 0 1px 0 rgba(255, 255, 255, 0.45);
}

/* Override Streamlit's 50% flex width so each column fills 100% of its grid slot */
.st-key-backend_pill [data-testid="stColumn"],
.st-key-backend_pill [data-testid="column"] {
    position: relative !important;
    z-index: 1 !important;
    width: 100% !important;
    max-width: 100% !important;
    flex: none !important;
    padding: 0 !important;
    min-width: 0 !important;
}

.st-key-backend_pill [data-testid="stVerticalBlock"],
.st-key-backend_pill [data-testid="stElementContainer"],
.st-key-backend_pill .element-container,
.st-key-backend_pill .stButton {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
}

.st-key-backend_pill button,
.st-key-backend_pill button:focus,
.st-key-backend_pill button:focus-visible,
.st-key-backend_pill button:active {
    width: 100% !important;
    max-width: 100% !important;
    min-height: 44px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    border-radius: 999px !important;
    padding: 0.45rem 0.75rem !important;
    white-space: nowrap !important;
    overflow: visible !important;
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    transition: transform 0.16s ease, background 0.2s ease !important;
}

.st-key-backend_pill button div,
.st-key-backend_pill button p {
    width: auto !important;
    max-width: none !important;
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: nowrap !important;
    text-align: center !important;
    margin: 0 !important;
}

.st-key-backend_pill button:active {
    transform: scale(0.97) !important;
}

/* Inactive pill button — dark & clearly legible */
.st-key-backend_pill button[data-testid="stBaseButton-secondary"]:hover,
.st-key-backend_pill button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.46) !important;
}

.st-key-backend_pill button[data-testid="stBaseButton-secondary"] p,
.st-key-backend_pill button[kind="secondary"] p {
    color: #2b1838 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    transition: color 0.25s ease !important;
}

.st-key-backend_pill button[data-testid="stBaseButton-secondary"]:hover p,
.st-key-backend_pill button[kind="secondary"]:hover p {
    color: #12081a !important;
}

/* Active pill button text */
.st-key-backend_pill button[data-testid="stBaseButton-primary"] p,
.st-key-backend_pill button[kind="primary"] p {
    color: #ffffff !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em;
    text-shadow: 0 1px 2px rgba(43, 16, 56, 0.22);
    transition: color 0.25s ease !important;
}

/* -----------------------------------------------------------------------
   TABS — Force dark text on inner <p> & replace default red highlight bar
   ----------------------------------------------------------------------- */
[data-testid="stTabs"] [data-baseweb="tab-list"],
.stTabs [data-baseweb="tab-list"] {
    gap: 1.5rem !important;
    border-bottom: 1px solid rgba(43, 16, 56, 0.14) !important;
    background: transparent !important;
}

[data-testid="stTabs"] button[data-baseweb="tab"],
[data-testid="stTabs"] button[data-baseweb="tab"] *,
.stTabs button[data-baseweb="tab"],
.stTabs button[data-baseweb="tab"] * {
    background: transparent !important;
    color: #3d284a !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    transition: color 0.2s ease !important;
}

[data-testid="stTabs"] button[data-baseweb="tab"] {
    padding: 0.6rem 0.25rem !important;
    border-bottom: 3px solid transparent !important;
}

[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
[data-testid="stTabs"] button[data-baseweb="tab"]:hover *,
.stTabs button[data-baseweb="tab"]:hover,
.stTabs button[data-baseweb="tab"]:hover * {
    color: #160a21 !important;
}

[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] *,
.stTabs button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"] * {
    color: #7c1c6b !important;
    font-weight: 700 !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-highlight"],
div[data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, #8c2378, #d95b38) !important;
    background-color: #8c2378 !important;
    height: 3px !important;
    border-radius: 999px !important;
}

[data-testid="stTabs"] [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-border"] {
    background-color: rgba(43, 16, 56, 0.14) !important;
}

/* Frosted File Uploader Dropzone */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.70) !important;
    border: 1.5px dashed rgba(140, 35, 120, 0.36) !important;
    border-radius: 16px !important;
    padding: 1.05rem 1.25rem !important;
    color: #1a1024 !important;
    transition: border-color 0.22s ease, background 0.22s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(217, 91, 56, 0.68) !important;
    background: rgba(255, 255, 255, 0.86) !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] div,
[data-testid="stFileUploaderDropzone"] small {
    color: #2f1e3b !important;
    font-weight: 500 !important;
}

[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] span,
[data-testid="stFileUploaderFile"] small,
[data-testid="stFileUploaderFile"] svg {
    color: #1a1024 !important;
    fill: #1a1024 !important;
}

/* Upload, Camera & Download buttons */
[data-testid="stFileUploaderDropzone"] button,
.stDownloadButton button,
[data-testid="stCameraInput"] button {
    background: linear-gradient(135deg, #8c2378 0%, #d95b38 100%) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.48rem 1.2rem !important;
    box-shadow: 0 5px 16px rgba(140, 35, 120, 0.28) !important;
    transition: transform 0.16s ease, box-shadow 0.22s ease !important;
}

[data-testid="stFileUploaderDropzone"] button *,
.stDownloadButton button *,
[data-testid="stCameraInput"] button * {
    color: #ffffff !important;
    fill: #ffffff !important;
}

[data-testid="stFileUploaderDropzone"] button:hover,
.stDownloadButton button:hover,
[data-testid="stCameraInput"] button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(217, 91, 56, 0.36) !important;
}

/* Camera input instructional text */
[data-testid="stCameraInput"] p,
[data-testid="stCameraInput"] label {
    color: #1a1024 !important;
}

/* Image captions */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #2f1e3b !important;
    font-weight: 600 !important;
}

/* Empty state glass panel */
.empty-glass {
    text-align: center;
    padding: 3.1rem 1.5rem;
    margin-top: 0.95rem;
    border-radius: 16px;
    border: 1.5px dashed rgba(140, 35, 120, 0.26);
    background: linear-gradient(
        135deg,
        rgba(246, 213, 247, 0.30),
        rgba(255, 255, 255, 0.50),
        rgba(251, 233, 215, 0.34)
    );
}

.empty-icon-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 54px;
    height: 54px;
    border-radius: 15px;
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(140, 35, 120, 0.22);
    box-shadow: 0 8px 20px rgba(90, 36, 86, 0.09);
    margin-bottom: 0.85rem;
}

.empty-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.14rem;
    font-weight: 700;
    color: #1a1024 !important;
    margin-bottom: 0.3rem;
}

.empty-sub {
    font-size: 0.9rem;
    font-weight: 500;
    color: #43324d !important;
}

/* Metric cards */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin: 0.3rem 0 1.05rem 0;
    animation: fadeLift 0.35s ease both;
}

.metric-card {
    background: var(--glass-strong);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    border-top: 3px solid #8c2378;
    border-radius: 16px;
    padding: 0.95rem 1.15rem;
    box-shadow: 0 8px 22px rgba(90, 36, 86, 0.08);
}

.metric-card.berry { border-top-color: #b83276; }
.metric-card.coral { border-top-color: #d95b38; }

.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #43324d !important;
}

.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: #1a1024 !important;
    margin-top: 0.2rem;
}

/* Detected class chips */
.chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.55rem 0 1.15rem 0;
    animation: fadeLift 0.4s ease both;
}

.chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.77rem;
    font-weight: 600;
    color: #3b1339 !important;
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(140, 35, 120, 0.30);
    padding: 0.32rem 0.82rem;
    border-radius: 999px;
    box-shadow: 0 3px 10px rgba(90, 36, 86, 0.06);
}

.footer-note {
    text-align: center;
    margin-top: 1.4rem;
    font-size: 0.84rem;
    font-weight: 500;
    color: #362540 !important;
}

.footer-note code {
    color: #7c1c6b !important;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(140, 35, 120, 0.24);
    padding: 0.14rem 0.46rem;
    border-radius: 6px;
}

@media (max-width: 720px) {
    .metric-grid {
        grid-template-columns: 1fr;
    }
    .st-key-backend_pill button p {
        font-size: 0.76rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading SSD MobileNetV3...")
def load_ssd_model():
    with open(COCO_PATH, "rt", encoding="utf-8") as f:
        class_names = f.read().rstrip("\n").split("\n")

    net = cv2.dnn_DetectionModel(str(SSD_WEIGHTS), str(SSD_CONFIG))
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)
    return net, class_names


@st.cache_resource(show_spinner="Loading YOLOv8m (first run downloads weights)...")
def load_yolo_model():
    from ultralytics import YOLO

    return YOLO("yolov8m.pt")


# ---------------------------------------------------------------------------
# Inference Helpers
# ---------------------------------------------------------------------------
def run_ssd(bgr_img: np.ndarray, conf_thres: float, nms_thres: float):
    net, class_names = load_ssd_model()
    annotated = bgr_img.copy()

    t0 = time.perf_counter()
    class_ids, confs, boxes = net.detect(
        annotated, confThreshold=conf_thres, nmsThreshold=nms_thres
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections = []
    box_color = (120, 35, 140)  # Deep Orchid #8c2378 in BGR

    if class_ids is not None and len(class_ids) > 0:
        for class_id, conf, box in zip(
            class_ids.flatten(), confs.flatten(), boxes
        ):
            idx = int(class_id) - 1
            name = (
                class_names[idx]
                if 0 <= idx < len(class_names)
                else f"class_{class_id}"
            )
            score = float(conf)
            detections.append((name, score))

            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)

            label = f"{name.upper()} {int(score * 100)}%"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            pill_y1 = max(y - th - 10, 0)
            pill_y2 = pill_y1 + th + 10
            cv2.rectangle(
                annotated, (x, pill_y1), (x + tw + 10, pill_y2), box_color, -1
            )
            cv2.putText(
                annotated,
                label,
                (x + 5, pill_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    rgb_out = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return rgb_out, detections, elapsed_ms


def run_yolo(bgr_img: np.ndarray, conf_thres: float):
    model = load_yolo_model()

    t0 = time.perf_counter()
    result = model.predict(bgr_img, conf=conf_thres, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            detections.append((result.names[cls_id], score))

    annotated_bgr = result.plot()
    rgb_out = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return rgb_out, detections, elapsed_ms


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-wrap">
  <div>
    <div class="hero-brand">
      <div class="hero-logo">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <path d="M4 8V5a1 1 0 0 1 1-1h3" stroke="#8c2378"/>
          <path d="M16 4h3a1 1 0 0 1 1 1v3" stroke="#d95b38"/>
          <path d="M20 16v3a1 1 0 0 1-1 1h-3" stroke="#8c2378"/>
          <path d="M8 20H5a1 1 0 0 1-1-1v-3" stroke="#d95b38"/>
          <circle cx="12" cy="12" r="3.2" fill="#d95b38" stroke="#2b1038" stroke-width="1.3"/>
        </svg>
      </div>
      <h1 class="hero-title">Object Detection</h1>
    </div>
    <p class="hero-sub">Compare lightweight SSD MobileNetV3 (OpenCV DNN) and YOLOv8m on uploaded or captured images.</p>
  </div>
  <div class="hero-badge">COCO · SSD MobileNetV3 &amp; YOLOv8m</div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Frosted Glass Detection Backend Animated Sliding Toggle (Above Upload)
# ---------------------------------------------------------------------------
is_ssd = st.session_state.backend == BACKEND_SSD
status_text = (
    "Fast CPU Mode · OpenCV DNN (320×320)"
    if is_ssd
    else "Precision Mode · Ultralytics YOLOv8m"
)

with st.container(key="backend_card"):
    left_col, right_col = st.columns([0.82, 1.68], vertical_alignment="center")

    with left_col:
        st.markdown(
            f"""
<div class="backend-meta">
  <div class="backend-label">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="7" y="7" width="10" height="10" rx="2" stroke="#8c2378"/>
      <path d="M12 2v3M12 19v3M2 12h3M19 12h3" stroke="#d95b38"/>
      <circle cx="12" cy="12" r="2" fill="#b83276"/>
    </svg>
    <span>Detection Backend</span>
  </div>
  <div class="backend-status" data-mode="{st.session_state.backend}">
    <span class="status-dot"></span>
    <span>{status_text}</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(key="backend_pill"):
            btn_col1, btn_col2 = st.columns([1, 1], gap="small")
            with btn_col1:
                render_pill_button(BACKEND_SSD, "btn_ssd", is_ssd, BACKEND_SSD)
            with btn_col2:
                render_pill_button(BACKEND_YOLO, "btn_yolo", not is_ssd, BACKEND_YOLO)

model_choice = st.session_state.backend

# ---------------------------------------------------------------------------
# Frosted Glass Upload & Camera Workspace
# ---------------------------------------------------------------------------
with st.container(key="workspace_card"):
    tab_upload, tab_camera = st.tabs(["Upload Image", "Use Camera"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop an image to run detection",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

    with tab_camera:
        captured = st.camera_input("Take a photo", label_visibility="collapsed")

    source = uploaded if uploaded is not None else captured

    if source is None:
        st.markdown(
            """
<div class="empty-glass">
  <div class="empty-icon-wrap">
    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 8V6a2 2 0 0 1 2-2h2" stroke="#8c2378"/>
      <path d="M16 4h2a2 2 0 0 1 2 2v2" stroke="#d95b38"/>
      <path d="M20 16v2a2 2 0 0 1-2 2h-2" stroke="#8c2378"/>
      <path d="M8 20H6a2 2 0 0 1-2-2v-2" stroke="#d95b38"/>
      <circle cx="12" cy="12" r="3" stroke="#b83276"/>
    </svg>
  </div>
  <div class="empty-title">No image selected</div>
  <div class="empty-sub">Upload a photo or switch to the Camera tab to run object detection.</div>
</div>
""",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Run Inference & Render Results
# ---------------------------------------------------------------------------
if source is not None:
    pil_img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    rgb_in = np.array(pil_img)
    bgr_in = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2BGR)

    if model_choice == BACKEND_SSD:
        missing = [
            p.name
            for p in (COCO_PATH, SSD_WEIGHTS, SSD_CONFIG)
            if not p.exists()
        ]
        if missing:
            st.error(f"Missing SSD model files: {', '.join(missing)}")
            st.stop()
        rgb_out, detections, elapsed_ms = run_ssd(bgr_in, CONF_THRES, NMS_THRES)
    else:
        rgb_out, detections, elapsed_ms = run_yolo(bgr_in, CONF_THRES)

    counts = Counter(name for name, _ in detections)
    avg_conf = (
        f"{(sum(s for _, s in detections) / len(detections)) * 100:.1f}%"
        if detections
        else "—"
    )

    st.markdown(
        f"""
<div class="metric-grid">
  <div class="metric-card">
    <div class="metric-label">Objects Found</div>
    <div class="metric-value">{len(detections)}</div>
  </div>
  <div class="metric-card berry">
    <div class="metric-label">Avg Confidence</div>
    <div class="metric-value">{avg_conf}</div>
  </div>
  <div class="metric-card coral">
    <div class="metric-label">Inference Time</div>
    <div class="metric-value">{elapsed_ms:.0f} ms</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if counts:
        chips_html = "".join(
            f'<span class="chip">{label}: {qty}</span>'
            for label, qty in counts.most_common()
        )
        st.markdown(
            f'<div class="chip-wrap">{chips_html}</div>',
            unsafe_allow_html=True,
        )

    with st.container(key="results_card"):
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            show_responsive_image(rgb_in, "Original")
        with col2:
            show_responsive_image(
                rgb_out,
                f"Detected · {model_choice.split(' (')[0]}",
            )

        buf = io.BytesIO()
        Image.fromarray(rgb_out).save(buf, format="PNG")
        st.download_button(
            label="Download Annotated Image",
            data=buf.getvalue(),
            file_name="detected_output.png",
            mime="image/png",
        )

st.markdown(
    '<div class="footer-note">Need live 720p webcam streaming? Run <code>main2.py</code> (YOLOv8m) or <code>main3.py</code> (SSD MobileNetV3) locally.</div>',
    unsafe_allow_html=True,
)
