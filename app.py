
import os
import tempfile
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =========================================================
# 1. APP CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Self-Evolving Industrial AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

WEIGHTS_PATH = os.path.join(
    MODEL_DIR, "industrial_continual_learning_final.weights.h5"
)
ANOMALY_PATH = os.path.join(
    MODEL_DIR, "industrial_anomaly_detector.pkl"
)
FEW_SHOT_PATH = os.path.join(
    MODEL_DIR, "few_shot_model.pkl"
)
REPLAY_PATH = os.path.join(
    MODEL_DIR, "replay_model.pkl"
)

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 512

CLASS_NAMES = [
    "Defect Class 1",
    "Defect Class 2",
    "Defect Class 3",
    "Defect Class 4"
]


# =========================================================
# 2. PREMIUM DARK INDUSTRIAL UI
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 0%, #102d49 0%, transparent 32%),
        linear-gradient(135deg, #07111f 0%, #0a1728 55%, #07111f 100%);
    color: #eaf3ff;
}

[data-testid="stSidebar"] {
    background: #081321;
    border-right: 1px solid #1d3854;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(115deg, #102c4b, #0d1d32);
    border: 1px solid #245077;
    border-radius: 20px;
    padding: 28px 30px;
    margin-bottom: 24px;
    box-shadow: 0 12px 35px rgba(0,0,0,.22);
}

.hero h1 {
    color: #ffffff;
    font-size: 34px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #a9c4df;
    margin-top: 10px;
    font-size: 14px;
}

.metric-card {
    background: linear-gradient(145deg, #132a43, #0c1c2f);
    border: 1px solid #244563;
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: #9eb7d1;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #ffffff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #51d8d0;
    font-size: 12px;
    margin-top: 4px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #eaf5ff;
    margin: 18px 0 12px 0;
}

.panel {
    background: #0d2034;
    border: 1px solid #24425f;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 15px;
}

.status-good {
    color: #55e0b0;
    font-weight: 700;
}

.status-warning {
    color: #ffca70;
    font-weight: 700;
}

.small-muted {
    color: #9db5ce;
    font-size: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg, #087fc5, #08b7b1);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #8cecff;
    color: white;
    filter: brightness(1.12);
}

.stTabs [data-baseweb="tab"] {
    color: #b6cce1;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #4bd8ed !important;
}

[data-testid="stFileUploader"] {
    background: #10243a;
    border: 1px dashed #34739a;
    border-radius: 14px;
    padding: 12px;
}

hr {
    border-color: #23415e;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL ARCHITECTURE
# =========================================================

@st.cache_resource(show_spinner="Loading industrial AI models...")
def load_models():

    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found: {WEIGHTS_PATH}"
        )

    # Reconstruct the nested MobileNetV2 feature model.
    inner_input = layers.Input(
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        name="input_layer_9"
    )

    preprocessed = layers.Lambda(
        lambda images: preprocess_input(images * 255.0),
        name="mobilenet_preprocessing"
    )(inner_input)

    backbone = MobileNetV2(
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        include_top=False,
        weights=None,
        name="mobilenetv2_1.00_224"
    )

    backbone.trainable = False

    x = backbone(preprocessed, training=False)

    pooled = layers.GlobalAveragePooling2D(
        name="global_average_pooling2d_2"
    )(x)

    dropped = layers.Dropout(
        0.3,
        name="dropout_2"
    )(pooled)

    feature_model = Model(
        inner_input,
        dropped,
        name="functional_12"
    )

    # Reconstruct the outer prediction model.
    outer_input = layers.Input(
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        name="input_layer_10"
    )

    features = feature_model(outer_input)

    predictions = layers.Dense(
        4,
        activation="sigmoid",
        name="dense_7"
    )(features)

    inspection_model = Model(
        outer_input,
        predictions,
        name="functional_13"
    )

    inspection_model.load_weights(WEIGHTS_PATH)

    # The anomaly detector must receive the same 1280-D
    # pooled features used during its original training.
    feature_extractor = Model(
        feature_model.input,
        feature_model.get_layer(
            "global_average_pooling2d_2"
        ).output
    )

    anomaly_detector = None
    few_shot_model = None
    replay_model = None

    if os.path.exists(ANOMALY_PATH):
        anomaly_detector = joblib.load(ANOMALY_PATH)

    if os.path.exists(FEW_SHOT_PATH):
        few_shot_model = joblib.load(FEW_SHOT_PATH)

    if os.path.exists(REPLAY_PATH):
        replay_model = joblib.load(REPLAY_PATH)

    return (
        inspection_model,
        feature_extractor,
        anomaly_detector,
        few_shot_model,
        replay_model
    )


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    array = np.asarray(
        image,
        dtype=np.float32
    )

    array = array / 255.0

    return np.expand_dims(array, axis=0)


# =========================================================
# 5. INSPECTION BACKEND
# =========================================================

def inspect_image(image, models):

    (
        inspection_model,
        feature_extractor,
        anomaly_detector,
        few_shot_model,
        replay_model
    ) = models

    image_array = prepare_image(image)

    probabilities = inspection_model.predict(
        image_array,
        verbose=0
    )[0]

    features = feature_extractor.predict(
        image_array,
        verbose=0
    )

    # Known defect classification.
    threshold = 0.5

    detected_indices = np.where(
        probabilities >= threshold
    )[0]

    detected_defects = [
        CLASS_NAMES[i] for i in detected_indices
    ]

    # Unknown anomaly detection.
    anomaly_status = "Not available"
    anomaly_score = None

    if anomaly_detector is not None:

        anomaly_prediction = anomaly_detector.predict(
            features
        )[0]

        anomaly_score = float(
            anomaly_detector.decision_function(features)[0]
        )

        if anomaly_prediction == -1:
            anomaly_status = "Unusual pattern detected"
        else:
            anomaly_status = "No anomaly flagged"

    # Few-shot classifier prediction.
    few_shot_result = "Not available"

    if few_shot_model is not None:
        try:
            few_shot_prediction = few_shot_model.predict(
                features
            )[0]

            few_shot_result = str(
                few_shot_prediction
            )

        except Exception as error:
            few_shot_result = f"Unavailable: {error}"

    # Overall inspection decision.
    if detected_defects:
        decision = "KNOWN DEFECT DETECTED"

    elif anomaly_status == "Unusual pattern detected":
        decision = "REVIEW REQUIRED - UNUSUAL PATTERN"

    else:
        decision = "NO DEFECT FLAGGED"

    return {
        "probabilities": probabilities,
        "defects": detected_defects,
        "anomaly_status": anomaly_status,
        "anomaly_score": anomaly_score,
        "few_shot_result": few_shot_result,
        "decision": decision
    }


# =========================================================
# 6. SESSION STATE AND HISTORY
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "inspection_count" not in st.session_state:
    st.session_state.inspection_count = 0

if "defect_count" not in st.session_state:
    st.session_state.defect_count = 0

if "anomaly_count" not in st.session_state:
    st.session_state.anomaly_count = 0


def save_result(result, source, frame_number=None, timestamp=None):

    st.session_state.inspection_count += 1

    if result["defects"]:
        st.session_state.defect_count += 1

    if result["anomaly_status"] == "Unusual pattern detected":
        st.session_state.anomaly_count += 1

    row = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "Frame": frame_number,
        "Video Time (seconds)": timestamp,
        "Detected Defects": ", ".join(result["defects"]) or "None",
        "Anomaly Status": result["anomaly_status"],
        "Anomaly Score": result["anomaly_score"],
        "Decision": result["decision"]
    }

    for i, probability in enumerate(result["probabilities"]):
        row[f"Class {i + 1} Probability"] = round(
            float(probability), 4
        )

    st.session_state.history.append(row)


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🏭 INDUSTRIAL AI")

    st.markdown(
        "<p class='small-muted'>SELF-EVOLVING INSPECTION PLATFORM</p>",
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Image Inspection",
            "Video Inspection",
            "AI Intelligence",
            "Inspection History",
            "Reports"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM INFORMATION")

    st.markdown(
        "<span class='status-good'>● Application running</span>",
        unsafe_allow_html=True
    )

    st.caption("MobileNetV2 + Isolation Forest")

    st.caption("Industrial steel defect inspection")

    st.divider()

    st.caption("Project | Self-Evolving Industrial AI")


# =========================================================
# 8. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🏭 Self-Evolving Industrial AI</h1>
    <p>
        Intelligent Visual Defect Inspection • Unknown Anomaly Discovery
        • Continual Learning
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 9. LOAD MODELS
# =========================================================

models = None
model_error = None

try:
    models = load_models()

except Exception as error:
    model_error = str(error)


if models is None:

    st.error(
        "AI model loading failed. Check the model files and architecture."
    )

    st.code(model_error)

    st.info(
        "Expected weights: models/industrial_continual_learning_final.weights.h5"
    )


# =========================================================
# 10. METRIC CARDS
# =========================================================

def metric_card(label, value, note):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 11. OVERVIEW
# =========================================================

if page == "Overview":

    st.markdown(
        "<div class='section-title'>Control Center Overview</div>",
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Inspections",
            st.session_state.inspection_count,
            "Current session"
        )

    with c2:
        metric_card(
            "Known Defects",
            st.session_state.defect_count,
            "Detected by CNN"
        )

    with c3:
        metric_card(
            "Unusual Patterns",
            st.session_state.anomaly_count,
            "Flagged by anomaly model"
        )

    with c4:
        metric_card(
            "AI Model",
            "READY" if models else "ERROR",
            "Model loading status"
        )

    st.markdown(
        "<div class='section-title'>Inspection Modules</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="panel">
            <h3>📷 Image Inspection</h3>
            <p class="small-muted">
                Upload an industrial steel image and inspect it
                for known defect classes and unusual patterns.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Image Inspection"):
            st.session_state.selected_page = "Image Inspection"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="panel">
            <h3>🎥 Video Inspection</h3>
            <p class="small-muted">
                Upload an industrial video and inspect selected
                frames for visual defects.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Video Inspection"):
            st.session_state.selected_page = "Video Inspection"
            st.rerun()

    st.markdown(
        "<div class='section-title'>Recent Activity</div>",
        unsafe_allow_html=True
    )

    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(st.session_state.history).tail(8),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No inspections performed in this session yet.")


# =========================================================
# 12. IMAGE INSPECTION
# =========================================================

elif page == "Image Inspection":

    st.markdown(
        "<div class='section-title'>📷 Intelligent Image Inspection</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Upload a steel product image to inspect known defects "
        "and unusual visual patterns."
    )

    uploaded_image = st.file_uploader(
        "Upload steel product image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="image_upload"
    )

    if uploaded_image:

        image = Image.open(uploaded_image).convert("RGB")

        left, right = st.columns([1.1, 1])

        with left:
            st.image(
                image,
                caption="Uploaded industrial image",
                use_container_width=True
            )

        with right:

            if st.button(
                "🚀 RUN AI INSPECTION",
                disabled=models is None
            ):

                with st.spinner("Analyzing image..."):

                    result = inspect_image(
                        image,
                        models
                    )

                    save_result(
                        result,
                        uploaded_image.name
                    )

                    st.session_state.last_image_result = result

        if "last_image_result" in st.session_state:

            result = st.session_state.last_image_result

            st.divider()

            st.markdown("### Inspection Decision")

            if result["defects"]:
                st.error(result["decision"])

            elif result["anomaly_status"] == "Unusual pattern detected":
                st.warning(result["decision"])

            else:
                st.success(result["decision"])

            st.markdown("### Known Defect Probabilities")

            probability_df = pd.DataFrame({
                "Defect Class": CLASS_NAMES,
                "Probability": [
                    float(p) for p in result["probabilities"]
                ]
            })

            st.bar_chart(
                probability_df.set_index("Defect Class")
            )

            for name, probability in zip(
                CLASS_NAMES, result["probabilities"]
            ):
                st.write(f"**{name}:** {probability * 100:.2f}%")

            st.markdown("### Unknown Anomaly Analysis")

            st.write(
                f"**Status:** {result['anomaly_status']}"
            )

            if result["anomaly_score"] is not None:
                st.write(
                    f"**Isolation Forest decision score:** "
                    f"{result['anomaly_score']:.5f}"
                )

            st.write(
                f"**Few-shot classifier:** {result['few_shot_result']}"
            )

            st.caption(
                "The CNN performs image-level classification, not "
                "pixel-level defect segmentation."
            )


# =========================================================
# 13. VIDEO INSPECTION
# =========================================================

elif page == "Video Inspection":

    st.markdown(
        "<div class='section-title'>🎥 Industrial Video Inspection</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Upload a manufacturing video. The application extracts "
        "sampled frames and analyzes each frame using the trained CNN."
    )

    video_file = st.file_uploader(
        "Upload industrial video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    interval = st.slider(
        "Inspect one frame every (seconds)",
        min_value=1,
        max_value=10,
        value=2
    )

    max_frames = st.slider(
        "Maximum frames to inspect",
        min_value=5,
        max_value=100,
        value=20
    )

    if video_file:

        st.video(video_file)

        if st.button(
            "🎬 START VIDEO INSPECTION",
            disabled=models is None
        ):

            temporary_path = None

            try:

                suffix = os.path.splitext(
                    video_file.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(video_file.getbuffer())
                    temporary_path = temp_file.name

                cap = cv2.VideoCapture(temporary_path)

                if not cap.isOpened():
                    raise ValueError(
                        "Unable to open video. Please upload a valid video."
                    )

                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0 or total_frames <= 0:
                    raise ValueError(
                        "Invalid video metadata or unsupported codec."
                    )

                duration = total_frames / fps

                st.write(
                    f"**Duration:** {duration:.2f} seconds"
                )

                st.write(
                    f"**FPS:** {fps:.2f} | "
                    f"**Total frames:** {total_frames}"
                )

                frame_step = max(
                    1, int(fps * interval)
                )

                frame_results = []
                processed = 0
                frame_number = 0

                progress = st.progress(0)
                status = st.empty()
                preview = st.empty()

                while processed < max_frames:

                    success, frame = cap.read()

                    if not success:
                        break

                    current_frame = frame_number
                    frame_number += 1

                    if current_frame % frame_step != 0:
                        continue

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    pil_image = Image.fromarray(rgb_frame)

                    result = inspect_image(
                        pil_image,
                        models
                    )

                    video_time = current_frame / fps

                    save_result(
                        result,
                        video_file.name,
                        frame_number=current_frame,
                        timestamp=round(video_time, 2)
                    )

                    frame_results.append({
                        "Frame": current_frame,
                        "Time (seconds)": round(video_time, 2),
                        "Defects": ", ".join(result["defects"]) or "None",
                        "Anomaly": result["anomaly_status"],
                        "Decision": result["decision"],
                        "Probabilities": result["probabilities"]
                    })

                    preview.image(
                        pil_image,
                        caption=(
                            f"Analyzing frame {current_frame} "
                            f"at {video_time:.2f} seconds"
                        ),
                        use_container_width=True
                    )

                    processed += 1

                    progress.progress(
                        min(processed / max_frames, 1.0)
                    )

                    status.write(
                        f"Inspected {processed} frames..."
                    )

                cap.release()

                if not frame_results:
                    st.warning(
                        "No frames were inspected. Check the video format."
                    )

                else:

                    st.session_state.last_video_results = frame_results

                    st.success(
                        f"Video inspection completed: {processed} frames analyzed."
                    )

            except Exception as error:

                st.error(
                    f"Video inspection failed: {error}"
                )

            finally:

                if temporary_path and os.path.exists(temporary_path):
                    os.remove(temporary_path)

    if "last_video_results" in st.session_state:

        frame_results = st.session_state.last_video_results

        st.divider()

        st.markdown("### Frame-wise Inspection Results")

        result_table = pd.DataFrame([
            {
                "Frame": item["Frame"],
                "Time (seconds)": item["Time (seconds)"],
                "Defects": item["Defects"],
                "Anomaly": item["Anomaly"],
                "Decision": item["Decision"]
            }
            for item in frame_results
        ])

        st.dataframe(
            result_table,
            use_container_width=True,
            hide_index=True
        )

        defect_frames = sum(
            bool(item["Defects"] != "None")
            for item in frame_results
        )

        anomaly_frames = sum(
            item["Anomaly"] == "Unusual pattern detected"
            for item in frame_results
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Frames Inspected",
                len(frame_results),
                "Sampled video frames"
            )

        with c2:
            metric_card(
                "Defect Frames",
                defect_frames,
                "CNN predictions"
            )

        with c3:
            metric_card(
                "Anomaly Frames",
                anomaly_frames,
                "Isolation Forest flags"
            )

        st.download_button(
            "⬇ Download Video Inspection CSV",
            result_table.to_csv(index=False).encode("utf-8"),
            file_name="video_inspection_report.csv",
            mime="text/csv"
        )

        st.caption(
            "This is frame-wise image inspection. It does not "
            "track defects across time or perform temporal video recognition."
        )


# =========================================================
# 14. AI INTELLIGENCE
# =========================================================

elif page == "AI Intelligence":

    st.markdown(
        "<div class='section-title'>🧠 AI Model Intelligence</div>",
        unsafe_allow_html=True
    )

    if models:

        (
            inspection_model,
            feature_extractor,
            anomaly_detector,
            few_shot_model,
            replay_model
        ) = models

        st.success("CNN inspection model loaded successfully.")

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("""
            <div class="panel">
                <h3>🧠 CNN - MobileNetV2</h3>
                <p class="small-muted">
                    Extracts visual features and predicts four
                    known defect classes.
                </p>
                <p class="status-good">● Loaded</p>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="panel">
                <h3>🔍 Isolation Forest</h3>
                <p class="small-muted">
                    Flags unusual feature patterns as potential
                    anomalies.
                </p>
            </div>
            """, unsafe_allow_html=True)

            if anomaly_detector is not None:
                st.success("Anomaly detector loaded.")
            else:
                st.warning("Anomaly detector file not found.")

        c3, c4 = st.columns(2)

        with c3:
            st.markdown("""
            <div class="panel">
                <h3>🎯 Few-Shot Classifier</h3>
                <p class="small-muted">
                    Uses the saved small-sample classifier
                    on extracted image features.
                </p>
            </div>
            """, unsafe_allow_html=True)

            if few_shot_model is not None:
                st.success("Few-shot model loaded.")
            else:
                st.warning("Few-shot model not found.")

        with c4:
            st.markdown("""
            <div class="panel">
                <h3>♻️ Continual Learning / Replay</h3>
                <p class="small-muted">
                    Saved replay experiment model for the
                    project's incremental learning demonstration.
                </p>
            </div>
            """, unsafe_allow_html=True)

            if replay_model is not None:
                st.success("Replay model loaded.")
            else:
                st.warning("Replay model not found.")

        st.markdown("### Model Architecture")

        st.code("""
Input steel image (128 x 512 x 3)
             |
             v
       Preprocessing
             |
             v
        MobileNetV2
             |
             v
    Global Average Pooling
             |
             v
       Dropout (0.3)
             |
             v
       Dense (4, Sigmoid)
             |
             v
   Four Known Defect Probabilities

Parallel feature path:
Pooled Features -> Isolation Forest -> Anomaly Flag
        """, language="text")

        st.info(
            "The saved few-shot and replay classifiers are displayed "
            "as separate experimental modules. They are not automatically "
            "part of the CNN's final decision."
        )

    else:
        st.error("AI models are not loaded. Resolve the model loading error first.")


# =========================================================
# 15. INSPECTION HISTORY
# =========================================================

elif page == "Inspection History":

    st.markdown(
        "<div class='section-title'>📋 Inspection History</div>",
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear Current Session History"):

            st.session_state.history = []
            st.session_state.inspection_count = 0
            st.session_state.defect_count = 0
            st.session_state.anomaly_count = 0

            st.rerun()

    else:
        st.info("No inspection records are available yet.")


# =========================================================
# 16. REPORTS
# =========================================================

elif page == "Reports":

    st.markdown(
        "<div class='section-title'>📊 Inspection Reports</div>",
        unsafe_allow_html=True
    )

    if st.session_state.history:

        report_df = pd.DataFrame(
            st.session_state.history
        )

        st.markdown("### Inspection Summary")

        st.write(
            f"Total inspections: **{len(report_df)}**"
        )

        st.write(
            f"Known defect records: **"
            f"{(report_df['Detected Defects'] != 'None').sum()}**"
        )

        st.write(
            f"Unusual pattern flags: **"
            f"{(report_df['Anomaly Status'] == 'Unusual pattern detected').sum()}**"
        )

        st.download_button(
            "⬇ DOWNLOAD COMPLETE CSV REPORT",
            report_df.to_csv(index=False).encode("utf-8"),
            file_name="industrial_ai_inspection_report.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Perform image or video inspections to generate reports."
        )


# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#7794b0; padding:12px;">
        SELF-EVOLVING INDUSTRIAL AI |
        Intelligent Visual Inspection Platform
        <br>
        <span style="font-size:11px;">
        CNN • MobileNetV2 • Isolation Forest • Few-Shot Learning • Replay Experiment
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
