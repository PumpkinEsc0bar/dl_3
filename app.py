import time
import numpy as np
import gradio as gr
from PIL import Image
import tensorflow as tf

MODEL_PATH = "pneumonia_cnn.keras"
IMG_SIZE = 128

model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(image: Image.Image) -> np.ndarray:
    """Converts uploaded RGB/RGBA/L image to 128x128x1 normalized grayscale tensor."""
    gray = image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.array(gray, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=(0, -1))

def classify_xray(image: Image.Image):
    if image is None:
        raise gr.Error("Please upload a chest X-ray image (JPG, JPEG, or PNG) before clicking Classify Image.")
    
    t0 = time.perf_counter()
    input_tensor = preprocess_image(image)
    pneumonia_prob = float(model.predict(input_tensor, verbose=0)[0][0])
    normal_prob = 1.0 - pneumonia_prob
    latency_ms = (time.perf_counter() - t0) * 1000.0

    predicted_class = "Pneumonia" if pneumonia_prob >= 0.5 else "Normal"
    
    class_probabilities = {
        "Normal": round(normal_prob, 4),
        "Pneumonia": round(pneumonia_prob, 4),
    }

    status_badge = (
        f"### Predicted Category: **{predicted_class}**\n"
        f"- **Pneumonia Probability:** `{pneumonia_prob * 100:.2f}%`\n"
        f"- **Normal Probability:** `{normal_prob * 100:.2f}%`\n"
        f"- **Inference Time:** `{latency_ms:.1f} ms`"
    )
    return predicted_class, class_probabilities, status_badge

def reset_interface():
    return None, "", {}, ""

with gr.Blocks(title="Chest X-Ray Pneumonia Classifier (Customized CNN)") as demo:
    gr.Markdown(
        """
        # 🫁 Human Disease Classification: Pneumonia Detection Using Customized CNN
        Upload an anterior-posterior chest X-ray radiograph (**JPG, JPEG, or PNG**) to classify whether 
        the scan exhibits visual patterns consistent with **Normal** lungs or **Pneumonia** using a 
        customized 3-block Convolutional Neural Network trained on a balanced 200-image subset.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Upload Chest X-Ray Image (JPG, JPEG, PNG)",
                sources=["upload"],
                height=340,
            )
            with gr.Row():
                classify_btn = gr.Button("🔍 Classify Image", variant="primary")
                clear_btn = gr.Button("🔄 Reset / Clear", variant="secondary")

        with gr.Column(scale=1):
            predicted_label_box = gr.Textbox(
                label="Predicted Category",
                placeholder="Upload an image and click 'Classify Image'...",
                interactive=False,
            )
            prob_output = gr.Label(
                num_top_classes=2,
                label="Class-Wise Model Probability Scores",
            )
            details_md = gr.Markdown("")

    gr.Markdown(
        """
        ---
        ### ⚠️ Academic & Research Disclaimer
        **This application is intended solely for academic learning and research.** The underlying customized CNN 
        was trained on a limited 200-image educational dataset, is **not clinically validated**, and **must not 
        be used to diagnose, treat, or guide medical decisions**. Do not upload images containing identifiable 
        patient information.
        """
    )

    classify_btn.click(
        fn=classify_xray,
        inputs=[image_input],
        outputs=[predicted_label_box, prob_output, details_md],
    )

    clear_btn.click(
        fn=reset_interface,
        inputs=[],
        outputs=[image_input, predicted_label_box, prob_output, details_md],
    )

if __name__ == "__main__":
    demo.launch()
