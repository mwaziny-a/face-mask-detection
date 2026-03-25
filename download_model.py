"""
One-time script: downloads best_model.keras from Kaggle and saves model metadata.
Run once before launching the Streamlit app:
    python download_model.py
"""

import os
import json
from pathlib import Path

# ── 1. Load .env ────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(Path(".env"))

kaggle_username = os.getenv("KAGGLE_USERNAME")
kaggle_key      = os.getenv("KAGGLE_KEY")

if not kaggle_username or not kaggle_key:
    raise EnvironmentError(
        "KAGGLE_USERNAME or KAGGLE_KEY missing from .env\n"
        "Expected format:\n  KAGGLE_USERNAME=ammarmwaziny\n  KAGGLE_KEY=KGAT_..."
    )

os.environ["KAGGLE_USERNAME"] = kaggle_username
os.environ["KAGGLE_KEY"]      = kaggle_key

# Write kaggle.json for the CLI
kaggle_dir = Path.home() / ".kaggle"
kaggle_dir.mkdir(exist_ok=True)
kj = kaggle_dir / "kaggle.json"
kj.write_text(f'{{"username":"{kaggle_username}","key":"{kaggle_key}"}}')
kj.chmod(0o600)
print(f"[OK] Kaggle credentials set for: {kaggle_username}")

# ── 2. Download model ───────────────────────────────────────────────────────
import kaggle as kaggle_api

MODEL_DIR  = Path("model")
MODEL_PATH = MODEL_DIR / "best_model.keras"
MODEL_DIR.mkdir(exist_ok=True)

if MODEL_PATH.exists():
    print(f"[SKIP] Model already exists ({MODEL_PATH.stat().st_size / 1_048_576:.1f} MB)")
else:
    print("Downloading best_model.keras from Kaggle … (134 MB, please wait)")
    kaggle_api.api.authenticate()
    kaggle_api.api.dataset_download_files(
        "ammarmwaziny/face-mask-detection-model",
        path=str(MODEL_DIR),
        unzip=True,
        force=False,
        quiet=False,
    )
    for z in MODEL_DIR.glob("*.zip"):
        z.unlink()
    print(f"[OK] Model saved → {MODEL_PATH}  ({MODEL_PATH.stat().st_size / 1_048_576:.1f} MB)")

# ── 3. Load model & save metadata ──────────────────────────────────────────
print("Loading model to read shape …")
import tensorflow as tf

model       = tf.keras.models.load_model(str(MODEL_PATH))
img_height  = model.input_shape[1]
img_width   = model.input_shape[2]
num_classes = model.output_shape[-1]

CLASS_MAP = {
    3: ["mask_weared_incorrect", "with_mask", "without_mask"],
    2: ["with_mask", "without_mask"],
    1: ["with_mask", "without_mask"],
}
class_names = CLASS_MAP.get(num_classes, [f"class_{i}" for i in range(num_classes)])

meta = {"img_height": img_height, "img_width": img_width, "class_names": class_names}
(MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
(MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))

print(f"[OK] model_meta.json saved")
print(f"     img_size   : {img_height}×{img_width}")
print(f"     num_classes: {num_classes}")
print(f"     class_names: {class_names}")
print("\n✅ Done! Run the app with:  streamlit run app.py")
