import io
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Efficient_Model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")
FRONTEND_PATH = os.path.join(BASE_DIR, "..", "frontend", "index.html")

IMG_SIZE = 260
UNKNOWN_THRESHOLD = float(os.getenv("UNKNOWN_THRESHOLD", "0.50"))
KNOWN_THRESHOLD = float(os.getenv("KNOWN_THRESHOLD", "0.80"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError(f"class_names.json not found: {CLASS_PATH}")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

unknown_index = next(
    (i for i, name in enumerate(class_names) if name.lower() == "unknown"), None
)
if unknown_index is None:
    raise ValueError("Unknown class missing from class_names.json")
if len(class_names) != model.output_shape[-1]:
    raise ValueError("Model output and class names do not match.")

# Warm up once so the first real request is not slow.
model(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), training=False)

app = FastAPI(
    title="AI Animal Classification API",
    description="EfficientNetB2 animal image classifier",
)

# For a public deployment with a separately hosted frontend,
# replace "*" with that frontend's domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """RGB, 260x260, pixel values kept in 0-255.

    Keras EfficientNet rescales inputs internally, so no /255 here.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)  # respect phone photo rotation
        image = image.convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid image file.")
    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Efficient_Model.keras",
        "classes": class_names,
        "unknown_threshold": UNKNOWN_THRESHOLD,
        "known_threshold": KNOWN_THRESHOLD,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Upload JPG, PNG or WEBP images only.")

    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 10 MB.")

    image_array = preprocess_image(image_bytes)
    probabilities = model(image_array, training=False).numpy()[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])
    unknown_probability = float(probabilities[unknown_index])

    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        {
            "class": class_names[int(i)],
            "confidence": round(float(probabilities[i]) * 100, 2),
        }
        for i in top_indices
    ]

    if predicted_index == unknown_index or unknown_probability >= UNKNOWN_THRESHOLD:
        status = "unknown"
        label = "Unfamiliar Image"
        message = "This image is not confidently recognized as a supported animal."
    elif confidence >= KNOWN_THRESHOLD:
        status = "known"
        label = predicted_class.capitalize()
        message = "Supported animal successfully identified."
    else:
        status = "uncertain"
        label = predicted_class.capitalize()
        message = "Prediction is uncertain. Human review is recommended."

    return {
        "status": status,
        "label": label,
        "predicted_class": predicted_class,
        "message": message,
        "confidence": round(confidence * 100, 2),
        "unknown_probability": round(unknown_probability * 100, 2),
        "top_predictions": top_predictions,
    }


@app.get("/")
def home():
    return FileResponse(FRONTEND_PATH)
