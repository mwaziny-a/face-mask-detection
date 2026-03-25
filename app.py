"""
Face Mask Detection — Streamlit App
====================================
Upload a photo and the model diagnoses whether the person is:
  • Wearing a mask correctly
  • Wearing a mask incorrectly
  • Not wearing a mask at all

Dependencies: tensorflow, streamlit, pillow, numpy
Run with:  streamlit run app.py
"""

import os
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# ── Paths ──────────────────────────────────────────────────────────────────
MODEL_DIR        = Path("model")
MODEL_PATH       = MODEL_DIR / "best_model.keras"
META_PATH        = MODEL_DIR / "model_meta.json"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# Fallback defaults (used if the notebook hasn't been run yet)
_DEFAULT_CLASS_NAMES = ["mask_weared_incorrect", "with_mask", "without_mask"]
_DEFAULT_IMG_SIZE    = (224, 224)

# ── Helpers ────────────────────────────────────────────────────────────────

def _load_meta() -> dict:
    """Load model metadata saved by the notebook, or use safe defaults."""
    if META_PATH.exists():
        with open(META_PATH) as f:
            return json.load(f)
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH) as f:
            return {"class_names": json.load(f),
                    "img_height": _DEFAULT_IMG_SIZE[0],
                    "img_width":  _DEFAULT_IMG_SIZE[1]}
    return {"class_names": _DEFAULT_CLASS_NAMES,
            "img_height": _DEFAULT_IMG_SIZE[0],
            "img_width":  _DEFAULT_IMG_SIZE[1]}


@st.cache_resource(show_spinner="Loading face-mask model …")
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(str(MODEL_PATH))


def preprocess(pil_img: Image.Image, height: int, width: int) -> np.ndarray:
    img = pil_img.convert("RGB").resize((width, height))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, H, W, 3)


def predict(model, arr: np.ndarray, class_names: list) -> list[tuple[str, float]]:
    """Return sorted (label, confidence%) pairs."""
    preds = model.predict(arr, verbose=0)[0]
    if len(preds) == 1:                  # sigmoid binary
        p = float(preds[0])
        probs = [1 - p, p]
        labels = class_names[:2] if len(class_names) >= 2 else ["with_mask", "without_mask"]
    else:
        probs  = preds.tolist()
        labels = class_names

    results = [(labels[i], round(probs[i] * 100, 2)) for i in range(len(labels))]
    return sorted(results, key=lambda x: x[1], reverse=True)


# ── Diagnosis label mapping ────────────────────────────────────────────────

DIAGNOSIS_CONFIG = {
    "with_mask": {
        "emoji": "✅",
        "color": "#28a745",
        "message": "Mask is being worn correctly.",
    },
    "without_mask": {
        "emoji": "❌",
        "color": "#dc3545",
        "message": "No mask detected. Please wear a mask in required areas.",
    },
    "mask_weared_incorrect": {
        "emoji": "⚠️",
        "color": "#ffc107",
        "message": "Mask is worn incorrectly. Please cover both nose and mouth.",
    },
}

def get_config(label: str) -> dict:
    return DIAGNOSIS_CONFIG.get(
        label,
        {"emoji": "🔍", "color": "#6c757d", "message": label.replace("_", " ").title()},
    )


# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Face Mask Detector",
    page_icon="😷",
    layout="centered",
)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/face-mask.png", width=80)
    st.title("Face Mask Detector")
    st.markdown(
        """
        **How to use:**
        1. Upload a clear photo containing a face.
        2. The model will analyse it automatically.
        3. Read the diagnosis result.

        ---
        **Model:** CNN trained on *Face-Mask-Detection* dataset  
        **Classes:**  
        - ✅ With mask  
        - ⚠️ Mask worn incorrectly  
        - ❌ Without mask
        """
    )
    st.markdown("---")
    if MODEL_PATH.exists():
        size_mb = MODEL_PATH.stat().st_size / 1_048_576
        st.success(f"Model loaded  ({size_mb:.0f} MB)")
    else:
        st.error("Model not found.\nRun the notebook first to download it.")

# ── Main Page ──────────────────────────────────────────────────────────────
st.title("😷 Face Mask Detection")
st.markdown(
    "Upload a photo and the AI will **diagnose** the mask status of the person in the image."
)

meta         = _load_meta()
class_names  = meta["class_names"]
img_height   = meta["img_height"]
img_width    = meta["img_width"]

model = load_model()

uploaded_file = st.file_uploader(
    "Choose an image (JPG / JPEG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Uploaded Photo")
        st.image(pil_img, use_container_width=True)

    with col2:
        st.subheader("Diagnosis")

        if model is None:
            st.error(
                "**Model file not found.**\n\n"
                "Please run all cells in `face_mask_detection.ipynb` "
                "to download `model/best_model.keras` first, then refresh this page."
            )
        else:
            with st.spinner("Analysing …"):
                arr     = preprocess(pil_img, img_height, img_width)
                results = predict(model, arr, class_names)

            top_label, top_conf = results[0]
            cfg = get_config(top_label)

            # Primary diagnosis box
            st.markdown(
                f"""
                <div style="background:{cfg['color']}22;border-left:5px solid {cfg['color']};
                            padding:16px 20px;border-radius:8px;margin-bottom:16px;">
                    <h2 style="margin:0;color:{cfg['color']};">{cfg['emoji']} {top_label.replace('_',' ').title()}</h2>
                    <p style="margin:6px 0 0 0;font-size:15px;">{cfg['message']}</p>
                    <p style="margin:4px 0 0 0;font-size:13px;color:#555;">
                        Confidence: <strong>{top_conf:.1f}%</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Confidence bar chart for all classes
            st.markdown("**Class probabilities**")
            for label, conf in results:
                c = get_config(label)
                st.markdown(
                    f"{c['emoji']} **{label.replace('_',' ').title()}**"
                )
                st.progress(
                    int(conf),
                    text=f"{conf:.1f}%",
                )

elif model is not None:
    st.info("⬆️  Upload an image above to get a diagnosis.")

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Model source: [Kaggle — ammarmwaziny/face-mask-detection-model]"
    "(https://www.kaggle.com/datasets/ammarmwaziny/face-mask-detection-model)"
)
