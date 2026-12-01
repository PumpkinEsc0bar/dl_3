import os
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Pneumonia X-Ray CNN Classifier",
    page_icon="🫁",
    layout="wide",
)

st.title("Human Disease Classification Using Customized CNN (Pneumonia Detection)")
st.caption(
    "Academic research and coursework demo using a 128×128 grayscale customized CNN "
    "(GlobalAveragePooling2D + Conv2D blocks). Not intended for clinical diagnosis."
)

MODEL_CANDIDATES = [
    Path("pneumonia_cnn.keras"),
    Path("models/pneumonia_cnn.keras"),
]
SAMPLES_DIR = Path("samples")
EVAL_IMG_PATH = Path("evaluation_results.png")


@st.cache_resource
def load_cnn_model():
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return tf.keras.models.load_model(candidate), candidate
    return None, None


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    gray = pil_img.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=(0, -1))


def list_sample_images(samples_dir: Path):
    if not samples_dir.exists() or not samples_dir.is_dir():
        return []
    exts = {".jpeg", ".jpg", ".png", ".webp"}
    return sorted(
        [p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )


def infer_true_label(filename: str):
    upper = filename.upper()
    if "PNEUMONIA" in upper:
        return "PNEUMONIA (1)"
    if "NORMAL" in upper:
        return "NORMAL (0)"
    return None


model, model_path = load_cnn_model()

with st.sidebar:
    st.header("Model Status")
    if model is not None:
        st.success(f"Loaded `{model_path}`")
        st.write(f"**Input shape:** `{model.input_shape}`")
        st.write(f"**Parameters:** `{model.count_params():,}`")
    else:
        st.warning(
            "No `pneumonia_cnn.keras` file found in the working directory. "
            "Run the training notebook first to generate the saved model."
        )

    threshold = st.slider(
        "Pneumonia Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

tab_predict, tab_results = st.tabs(["Sample & Upload Inference", "Evaluation Results"])

with tab_predict:
    col_input, col_output = st.columns([1, 1], gap="large")

    selected_img = None
    source_caption = ""
    true_label_hint = None

    with col_input:
        st.subheader("1. Choose a Repo Sample or Upload an X-Ray")
        sample_files = list_sample_images(SAMPLES_DIR)
        input_mode = st.radio(
            "Input source",
            options=["Repo `samples/` folder", "Upload image"],
            horizontal=True,
        )

        if input_mode == "Repo `samples/` folder":
            if sample_files:
                selected_name = st.selectbox(
                    "Select sample image",
                    options=[p.name for p in sample_files],
                )
                chosen_path = SAMPLES_DIR / selected_name
                selected_img = Image.open(chosen_path)
                source_caption = f"Repo sample: `{chosen_path}`"
                true_label_hint = infer_true_label(selected_name)
            else:
                st.info(f"No sample images found in `{SAMPLES_DIR}/`.")
        else:
            uploaded = st.file_uploader(
                "Upload a Chest X-Ray image",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded is not None:
                selected_img = Image.open(uploaded)
                source_caption = f"Uploaded file: `{uploaded.name}`"
                true_label_hint = infer_true_label(uploaded.name)

        if selected_img is not None:
            st.image(selected_img, caption=source_caption, use_container_width=True)
            if true_label_hint:
                st.caption(f"Filename label hint: **{true_label_hint}**")

    with col_output:
        st.subheader("2. Prediction")
        if selected_img is None:
            st.info("Select an image from `samples/` or upload one to run inference.")
        elif model is None:
            st.error("Model not loaded; cannot compute prediction.")
        else:
            tensor = preprocess_image(selected_img)
            prob_pneumonia = float(model.predict(tensor, verbose=0)[0][0])
            pred_class = "PNEUMONIA" if prob_pneumonia >= threshold else "NORMAL"
            confidence = prob_pneumonia if pred_class == "PNEUMONIA" else (1.0 - prob_pneumonia)

            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", pred_class)
            m2.metric("Confidence", f"{confidence * 100:.2f}%")

            st.progress(min(max(prob_pneumonia, 0.0), 1.0))
            st.write(f"**Pneumonia probability:** `{prob_pneumonia:.4f}` (threshold: `{threshold:.2f}`)")

with tab_results:
    st.subheader("Training & Test Evaluation (`evaluation_results.png`)")
    if EVAL_IMG_PATH.exists():
        st.image(
            str(EVAL_IMG_PATH),
            caption="Training/Validation Curves and Independent Test Set Confusion Matrix",
            use_container_width=True,
        )
    else:
        st.warning(
            f"`{EVAL_IMG_PATH}` was not found in the repository root. "
            "Run Cell 5 of the training notebook to generate `evaluation_results.png`."
        )
