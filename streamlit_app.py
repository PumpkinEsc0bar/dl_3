from pathlib import Path
import time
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
    "Course Lab Demo · Balanced 400-Sample Subset (200 Normal, 200 Pneumonia) · "
    "70/15/15 Patient-Aware Split · 128×128 Grayscale Customized CNN · "
    "Academic research only — not a medical diagnostic tool."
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


def get_layer_summary(cnn_model) -> str:
    if cnn_model is None:
        return "Not loaded"
    names = [type(layer).__name__ for layer in cnn_model.layers]
    return " → ".join(names)


model, model_path = load_cnn_model()

with st.sidebar:
    st.header("Requirements & Model Status")
    if model is not None:
        st.success(f"Model ready: `{model_path}`")
        st.write(f"**Input shape:** `{model.input_shape}` (128×128×1 grayscale)")
        st.write(f"**Output shape:** `{model.output_shape}` (sigmoid binary probability)")
        st.write(f"**Total parameters:** `{model.count_params():,}`")
    else:
        st.warning(
            "`pneumonia_cnn.keras` not found. Run the training notebook first to save the model."
        )

    threshold = st.slider(
        "Pneumonia Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.markdown("**Lab Scope & Requirements**")
    st.markdown(
        "- **Dataset:** Chest X-Ray (200 Normal / 200 Pneumonia)\n"
        "- **Split:** 70% Train / 15% Val / 15% Test (patient-grouped)\n"
        "- **Preprocessing:** Grayscale, `128×128`, `[0, 1]` float32\n"
        "- **Model:** Custom CNN (`GlobalAveragePooling2D`, no pretrained backbone)\n"
        "- **Metrics:** Accuracy, Precision, Recall, Specificity, F1, Loss, Latency"
    )

tab_predict, tab_reqs, tab_results = st.tabs(
    ["Inference & Samples", "Lab Requirements", "Evaluation Results"]
)

with tab_predict:
    col_input, col_output = st.columns([1, 1], gap="large")

    selected_img = None
    source_caption = ""
    true_label_hint = None

    with col_input:
        st.subheader("1. Select Repo Sample or Upload Image")
        input_mode = st.radio(
            "Image source",
            options=["Repo `samples/` folder", "Upload X-Ray image"],
            horizontal=True,
        )

        sample_files = list_sample_images(SAMPLES_DIR)

        if input_mode == "Repo `samples/` folder":
            if sample_files:
                selected_name = st.selectbox(
                    "Choose a file from `samples/`",
                    options=[p.name for p in sample_files],
                    key="sample_selector",
                )
                b_prev, b_next, b_clear = st.columns(3)
                with b_prev:
                    if st.button("Previous Sample", use_container_width=True):
                        idx = [p.name for p in sample_files].index(selected_name)
                        prev_name = sample_files[(idx - 1) % len(sample_files)].name
                        st.session_state["sample_selector"] = prev_name
                        st.session_state.pop("last_prediction", None)
                        st.rerun()
                with b_next:
                    if st.button("Next Sample", use_container_width=True):
                        idx = [p.name for p in sample_files].index(selected_name)
                        next_name = sample_files[(idx + 1) % len(sample_files)].name
                        st.session_state["sample_selector"] = next_name
                        st.session_state.pop("last_prediction", None)
                        st.rerun()
                with b_clear:
                    if st.button("Reset Result", use_container_width=True):
                        st.session_state.pop("last_prediction", None)
                        st.rerun()

                chosen_path = SAMPLES_DIR / st.session_state["sample_selector"]
                selected_img = Image.open(chosen_path)
                source_caption = f"Repo sample: `{chosen_path}`"
                true_label_hint = infer_true_label(chosen_path.name)
            else:
                st.info(f"No images found in `{SAMPLES_DIR}/`.")
        else:
            uploaded = st.file_uploader(
                "Upload a Chest X-Ray image",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if st.button("Clear Prediction", use_container_width=True):
                st.session_state.pop("last_prediction", None)
                st.rerun()
            if uploaded is not None:
                selected_img = Image.open(uploaded)
                source_caption = f"Uploaded image: `{uploaded.name}`"
                true_label_hint = infer_true_label(uploaded.name)

        if selected_img is not None:
            st.image(selected_img, caption=source_caption, use_container_width=True)
            if true_label_hint:
                st.caption(f"Filename label hint: **{true_label_hint}**")

    with col_output:
        st.subheader("2. Run Classification")
        run_btn = st.button(
            "Run Prediction",
            type="primary",
            use_container_width=True,
            disabled=(selected_img is None or model is None),
        )

        if selected_img is None:
            st.info("Select an image from `samples/` or upload one to enable prediction.")
        elif model is None:
            st.error("Loaded model not found (`pneumonia_cnn.keras`).")

        if run_btn and selected_img is not None and model is not None:
            tensor = preprocess_image(selected_img)
            t0 = time.perf_counter()
            prob_pneumonia = float(model.predict(tensor, verbose=0)[0][0])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            pred_class = "PNEUMONIA" if prob_pneumonia >= threshold else "NORMAL"
            confidence = (
                prob_pneumonia if pred_class == "PNEUMONIA" else (1.0 - prob_pneumonia)
            )
            st.session_state["last_prediction"] = {
                "source": source_caption,
                "pred_class": pred_class,
                "prob_pneumonia": prob_pneumonia,
                "confidence": confidence,
                "latency_ms": latency_ms,
                "threshold": threshold,
                "hint": true_label_hint,
            }

        pred_data = st.session_state.get("last_prediction")
        if pred_data is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", pred_data["pred_class"])
            m2.metric("Confidence", f"{pred_data['confidence'] * 100:.2f}%")
            m3.metric("Inference Time", f"{pred_data['latency_ms']:.2f} ms")

            st.progress(min(max(pred_data["prob_pneumonia"], 0.0), 1.0))
            st.write(
                f"**Pneumonia probability:** `{pred_data['prob_pneumonia']:.4f}` "
                f"(threshold: `{pred_data['threshold']:.2f}`)"
            )
            if pred_data.get("hint"):
                st.caption(f"Reference filename hint: {pred_data['hint']}")

with tab_reqs:
    st.subheader("Assignment Requirements Checklist")
    st.markdown(
        "| Requirement | Specification in This Project |\n"
        "| --- | --- |\n"
        "| **Dataset & Balance** | Chest X-Ray (Pneumonia); 400 balanced images (200 Normal, 200 Pneumonia) |\n"
        "| **Data Splitting** | 70% Train (280) / 15% Validation (60) / 15% Test (60), patient-grouped with zero overlap |\n"
        "| **Preprocessing** | Grayscale (`1` channel), resized to `128×128`, normalized to `[0.0, 1.0]` `float32` |\n"
        "| **Augmentation Scope** | Applied strictly to training batches (`RandomRotation`, `RandomZoom`, `RandomTranslation`); Val/Test untouched |\n"
        "| **Customized CNN** | Built from scratch (`Conv2D` + `MaxPooling2D` + `GlobalAveragePooling2D` + `Dropout` + `Dense`), no pretrained backbone |\n"
        "| **Evaluation Metrics** | Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, Train/Val Loss, Training Time, Model Size, Inference Latency |"
    )

    st.divider()
    st.subheader("Interactive Runtime Verification Buttons")
    b_check_repo, b_check_model = st.columns(2)

    with b_check_repo:
        if st.button("Verify Repo Assets (`samples/` & `evaluation_results.png`)", use_container_width=True):
            files = list_sample_images(SAMPLES_DIR)
            eval_exists = EVAL_IMG_PATH.exists()
            st.write(f"- `samples/` folder exists: `{SAMPLES_DIR.exists()}` ({len(files)} image(s) found)")
            st.write(f"- `evaluation_results.png` exists: `{eval_exists}`")

    with b_check_model:
        if st.button("Inspect Model Architecture & Tensor Shapes", use_container_width=True):
            if model is None:
                st.error("Model `pneumonia_cnn.keras` is not available.")
            else:
                st.write(f"- Input shape: `{model.input_shape}`")
                st.write(f"- Output shape: `{model.output_shape}`")
                st.write(f"- Parameter count: `{model.count_params():,}`")
                st.write(f"- Layer sequence: `{get_layer_summary(model)}`")

with tab_results:
    st.subheader("Training & Test Evaluation (`evaluation_results.png`)")
    col_view_btn, col_info_btn = st.columns(2)
    with col_view_btn:
        full_width_img = st.button("Toggle Full-Width View", use_container_width=True)
    with col_info_btn:
        show_metrics_guide = st.button("Show Reported Metrics Guide", use_container_width=True)

    if show_metrics_guide:
        st.info(
            "Evaluation metrics generated in Cell 5 of the notebook cover: "
            "**Accuracy**, **Precision**, **Recall / Sensitivity**, **Specificity**, **F1-Score**, "
            "**Best Train/Val Loss**, **Training Time (s)**, **Saved Model Size (MB)**, and **Single-Image Inference Latency (ms)**."
        )

    if EVAL_IMG_PATH.exists():
        st.image(
            str(EVAL_IMG_PATH),
            caption="Training/Validation Accuracy & Loss Curves and Independent Test Set Confusion Matrix",
            use_container_width=True,
        )
    else:
        st.warning(
            f"`{EVAL_IMG_PATH}` was not found in the repository root. "
            "Run Cell 5 of the training notebook to generate `evaluation_results.png`."
        )
