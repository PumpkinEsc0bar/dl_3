import os
import time
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

MODEL_PATH = "pneumonia_cnn.keras"
IMG_SIZE = 128

st.set_page_config(
    page_title="Chest X-Ray Pneumonia Classifier (Customized CNN)",
    page_icon="🫁",
    layout="wide",
)

@st.cache_resource
def load_cnn_model(path: str):
    return tf.keras.models.load_model(path)

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Converts uploaded RGB/RGBA/L image to 128x128x1 normalized grayscale tensor."""
    gray = image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.array(gray, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=(0, -1))

def reset_state():
    st.session_state["uploader_key"] += 1
    st.session_state["result"] = None

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "result" not in st.session_state:
    st.session_state["result"] = None

st.title("🫁 Human Disease Classification: Pneumonia Detection Using Customized CNN")
st.markdown(
    "Upload an anterior-posterior chest X-ray radiograph (**JPG, JPEG, or PNG**) to classify whether "
    "the scan exhibits visual patterns consistent with **Normal** lungs or **Pneumonia** using a "
    "customized 3-block Convolutional Neural Network trained on a balanced 200-image subset."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file `{MODEL_PATH}` not found in the repository root. "
        "Please place your trained `pneumonia_cnn.keras` file alongside `streamlit_app.py`."
    )
    st.stop()

model = load_cnn_model(MODEL_PATH)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray Image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key=f"xray_uploader_{st.session_state['uploader_key']}",
    )

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file)
        st.image(pil_image, caption="Uploaded Chest X-Ray Preview", use_container_width=True)

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        classify_clicked = st.button("🔍 Classify Image", type="primary", use_container_width=True)
    with btn_col2:
        st.button("🔄 Reset / Clear", on_click=reset_state, use_container_width=True)

with col_right:
    st.subheader("Classification Output")

    if classify_clicked:
        if uploaded_file is None:
            st.warning("Please upload a chest X-ray image (JPG, JPEG, or PNG) before clicking Classify Image.")
        else:
            t0 = time.perf_counter()
            input_tensor = preprocess_image(pil_image)
            pneumonia_prob = float(model.predict(input_tensor, verbose=0)[0][0])
            normal_prob = 1.0 - pneumonia_prob
            latency_ms = (time.perf_counter() - t0) * 1000.0

            predicted_class = "Pneumonia" if pneumonia_prob >= 0.5 else "Normal"
            st.session_state["result"] = {
                "predicted_class": predicted_class,
                "pneumonia_prob": pneumonia_prob,
                "normal_prob": normal_prob,
                "latency_ms": latency_ms,
            }

    res = st.session_state["result"]
    if res is None:
        st.info("Upload an image and click **Classify Image** to view predictions and class probabilities.")
    else:
        if res["predicted_class"] == "Pneumonia":
            st.error(f"### Predicted Category: **{res['predicted_class']}**")
        else:
            st.success(f"### Predicted Category: **{res['predicted_class']}**")

        st.markdown("#### Class-Wise Model Probability Scores")
        st.write(f"**Normal:** `{res['normal_prob'] * 100:.2f}%`")
        st.progress(min(max(res["normal_prob"], 0.0), 1.0))

        st.write(f"**Pneumonia:** `{res['pneumonia_prob'] * 100:.2f}%`")
        st.progress(min(max(res["pneumonia_prob"], 0.0), 1.0))

        st.caption(f"Single-image inference latency: {res['latency_ms']:.1f} ms")

st.divider()
st.warning(
    "**⚠️ Academic & Research Disclaimer:** This application is intended solely for academic learning "
    "and research. The underlying customized CNN was trained on a limited 200-image educational dataset, "
    "is **not clinically validated**, and **must not be used to diagnose, treat, or guide medical decisions**. "
    "Do not upload images containing identifiable patient information."
)
