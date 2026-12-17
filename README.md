<div align="center">

<img src="./banner.svg" alt="Real-Time Object Detection Banner" width="100%" />

<br/><br/>

[![Python](https://img.shields.io/badge/Python-3.8+-AED1EF?style=for-the-badge&logo=python&logoColor=AED1EF&labelColor=1A1226)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-DNN-F2DFC1?style=for-the-badge&logo=opencv&logoColor=F2DFC1&labelColor=1A1226)](https://opencv.org/)
[![YOLOv8m](https://img.shields.io/badge/YOLOv8m-Ultralytics-F0B9EF?style=for-the-badge&logo=yolo&logoColor=F0B9EF&labelColor=1A1226)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-AED1EF?style=for-the-badge&logo=streamlit&logoColor=AED1EF&labelColor=1A1226)](https://streamlit.io/)

<br/>

[![Launch Live Demo](https://img.shields.io/badge/▶_Launch_Live_Web_App-Streamlit_Cloud-F0B9EF?style=for-the-badge&labelColor=1A1226)](https://your-streamlit-app-link.streamlit.app)

<br/>

[✨ Highlights](#-highlights) ·
[🧠 Pipeline](#-architecture-pipeline) ·
[⚖️ Model Comparison](#️-model-comparison) ·
[🚀 Quick Start](#-quick-start) ·
[📂 Structure](#-project-structure) ·
[❓ FAQ](#-troubleshooting--faq)

</div>

---

## ✨ Highlights

| Feature | What It Does |
| :--- | :--- |
| **Animated Backend Switcher** | Toggle live between **SSD MobileNetV3 (CPU)** and **YOLOv8m (High Accuracy)** inside the glassmorphic Streamlit UI. |
| **Dual Input Modes** | Upload `JPG`, `PNG`, or `WEBP` photos—or capture snapshots straight from your laptop/phone camera in the browser. |
| **Live Telemetry & Export** | Tracks **Objects Found**, **Average Confidence**, **Inference Time (ms)**, per-class count chips, and 1-click PNG download. |
| **720p Local Webcam Scripts** | Dedicated real-time desktop scripts (`main2.py` & `main3.py`) with Non-Maximum Suppression (`0.4`) and readable label pills. |
| **Lightweight Git Repository** | `yolov8m.pt` is excluded via `.gitignore` and auto-downloads via Ultralytics on first run. |

---

## 🧠 Architecture Pipeline

```mermaid
flowchart LR
    A[Image Upload / Browser Cam / 720p Webcam] --> B{Select Backend}
    B -->|Fast CPU| C[SSD MobileNetV3<br/>OpenCV DNN · 320×320]
    B -->|High Accuracy| D[YOLOv8m<br/>Ultralytics PyTorch]
    C --> E[Confidence ≥ 0.50 & NMS 0.40]
    D --> F[Confidence ≥ 0.50]
    E --> G[Annotated Image + Live Metrics]
    F --> G
```

---

## ⚖️ Model Comparison

| Script | Engine | Framework | COCO Classes | Stream / Input | Best Use Case |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `app.py` | **SSD MobileNetV3 + YOLOv8m** | Streamlit + OpenCV + Ultralytics | 91 / 80 | Image upload & browser camera | Live web showcase & side-by-side comparison |
| `main2.py` | **YOLOv8m** | Ultralytics (`ultralytics`) | 80 | 1280×720 local webcam | Highest accuracy on complex scenes |
| `main3.py` | **SSD MobileNetV3 Large** | OpenCV DNN (`cv2.dnn`) | 91 | 1280×720 local webcam | Fast, lightweight CPU-only inference |

---

## 🚀 Quick Start

<details open>
<summary><strong>1. Clone & Install Dependencies</strong></summary>

<br/>

```bash
git clone [https://github.com/riteshh-01/Object-Detection.git](https://github.com/riteshh-01/Object-Detection.git)
cd Object-Detection
pip install -r requirements.txt
```

</details>

<details open>
<summary><strong>2. Launch the Interactive Streamlit Web App</strong></summary>

<br/>

```bash
streamlit run app.py
```

Open the local URL printed in your terminal to switch models with the animated toggle, upload or snap a photo, inspect detection metrics, and download the annotated PNG.

</details>

<details>
<summary><strong>3. Run Local Real-Time 720p Webcam Detection</strong></summary>

<br/>

> Press **`q`** inside the OpenCV window at any time to exit.

```bash
# High-accuracy YOLOv8 Medium (auto-downloads yolov8m.pt on first run)
python main2.py

# Lightweight OpenCV DNN SSD MobileNetV3 (with NMS & confidence pills)
python main3.py
```

> **Note:** Local OpenCV desktop windows require `opencv-python` instead of `opencv-python-headless`.

</details>

---

## 📂 Project Structure

<details>
<summary><strong>Click to expand repository tree</strong></summary>

<br/>

```text
Object-Detection/
├── app.py                                        # Streamlit glassmorphic web app (both models)
├── main2.py                                      # Local 720p webcam detector (YOLOv8m)
├── main3.py                                      # Local 720p webcam detector (SSD MobileNetV3 + NMS)
├── coco.names                                    # COCO class labels for SSD MobileNetV3
├── frozen_inference_graph.pb                     # Pre-trained SSD MobileNetV3 weights
├── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt  # SSD MobileNetV3 network graph config
├── banner.svg                                    # Gradient README hero banner
├── footer.svg                                    # Gradient README footer
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Ignores cache, zip archives, and yolov8*.pt
└── README.md
```

</details>

---

## ❓ Troubleshooting & FAQ

<details>
<summary><strong>Why is <code>yolov8m.pt</code> not in this repository?</strong></summary>

<br/>

At ~50 MB, committing model weights bloats repository clones. Ultralytics automatically downloads `yolov8m.pt` on the first run of `app.py` or `main2.py`.

</details>

<details>
<summary><strong><code>cv2.imshow()</code> fails locally after installing <code>requirements.txt</code></strong></summary>

<br/>

`requirements.txt` uses `opencv-python-headless` for Linux cloud deployment on Streamlit Cloud. For local desktop webcam windows (`main2.py` / `main3.py`), install the GUI build:

```bash
pip install opencv-python
```

</details>

<details>
<summary><strong>Which model should I pick inside the web app?</strong></summary>

<br/>

- Pick **SSD MobileNetV3 (CPU)** for near-instant inference on CPU environments.
- Pick **YOLOv8m (High Accuracy)** when detecting smaller, overlapping, or cluttered objects.

</details>

---

<div align="center">
  <a href="https://github.com/riteshh-01">
    <img src="./footer.svg" alt="Built by riteshh-01" width="100%" />
  </a>
</div>
