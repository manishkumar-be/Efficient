"""AI Animal Classifier - lightweight FastAPI backend (CPU only).

Endpoints:  /  (website)   /predict  (image prediction)   /health  (status)

Model runtime:
  1. TensorFlow Lite (package "ai-edge-litert") with Efficient_Model.tflite.
     About 150 MB of RAM - fits Render's 512 MB free instance.
  2. Fallback: full TensorFlow (CPU) with Efficient_Model.keras, used only if
     ai-edge-litert or the .tflite file is missing. Needs about 900 MB of RAM,
     so it requires a Render instance with 2 GB.

Efficient_Model.tflite is a float32 conversion of Efficient_Model.keras
(same architecture and weights, no retraining, no quantization).

Start (from the repository root):  uvicorn backend.app:app --host 0.0.0.0 --port $PORT
Start (from the backend folder):   uvicorn app:app --host 0.0.0.0 --port $PORT
"""

import os

# CPU only: hide GPUs and quiet TensorFlow logs. Must run before any TensorFlow import.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Limit glibc malloc arenas (same effect as MALLOC_ARENA_MAX=2). Without this,
# each server thread can keep its own memory pool, and RAM climbed to ~500 MB
# under 20 parallel uploads in testing; with it, peak stayed around 230 MB.
try:
    import ctypes

    ctypes.CDLL("libc.so.6").mallopt(-8, int(os.getenv("MALLOC_ARENA_MAX", "2")))  # -8 = M_ARENA_MAX
except (OSError, AttributeError):
    pass  # not glibc (e.g. Windows/macOS local runs) - safe to skip

import gc
import io
import json
import logging
import threading

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("animal-classifier")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KERAS_PATH = os.path.join(BASE_DIR, "Efficient_Model.keras")
TFLITE_PATH = os.path.join(BASE_DIR, "Efficient_Model.tflite")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")
FRONTEND_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "frontend", "index.html"))

IMG_SIZE = 260
UNKNOWN_THRESHOLD = float(os.getenv("UNKNOWN_THRESHOLD", "0.50"))
KNOWN_THRESHOLD = float(os.getenv("KNOWN_THRESHOLD", "0.80"))
NUM_THREADS = int(os.getenv("NUM_THREADS", "1"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 MB
QUEUE_WAIT_SECONDS = 60               # how long a request waits for its turn

Image.MAX_IMAGE_PIXELS = 40_000_000   # refuse decompression bombs
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}  # MPO = multi-picture JPEG from some phones

# ---------------------------------------------------------------------------
# Model (loaded once at startup)
# ---------------------------------------------------------------------------
class_names = []
unknown_index = None
runtime = None
model_error = None
_predict_fn = None

# Only one prediction runs at a time, so parallel requests cannot multiply RAM use.
predict_lock = threading.Lock()


def _load_tflite():
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=TFLITE_PATH, num_threads=NUM_THREADS)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    if tuple(inp["shape"][1:]) != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(f"Unexpected TFLite input shape {inp['shape']}")

    def predict(x):
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])[0].copy()

    return predict, int(out["shape"][-1]), "tflite"


def _load_tensorflow():
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(NUM_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(NUM_THREADS)
    except (RuntimeError, ValueError) as exc:
        log.info("TensorFlow config unchanged: %s", exc)

    model = tf.keras.models.load_model(KERAS_PATH, compile=False)

    def predict(x):
        return model(x, training=False).numpy()[0]

    return predict, int(model.output_shape[-1]), "tensorflow-keras"


def load_model():
    global class_names, unknown_index, runtime, model_error, _predict_fn
    try:
        with open(CLASS_PATH, "r", encoding="utf-8") as f:
            names = json.load(f)
        idx = next((i for i, n in enumerate(names) if str(n).lower() == "unknown"), None)
        if idx is None:
            raise ValueError("Unknown class missing from class_names.json")

        try:
            import ai_edge_litert  # noqa: F401
            use_tflite = os.path.exists(TFLITE_PATH)
        except ImportError:
            use_tflite = False

        if use_tflite:
            fn, n_outputs, rt = _load_tflite()
        else:
            if not os.path.exists(KERAS_PATH):
                raise FileNotFoundError(f"Model file not found: {KERAS_PATH}")
            fn, n_outputs, rt = _load_tensorflow()

        if n_outputs != len(names):
            raise ValueError(f"Model has {n_outputs} outputs but class_names.json has {len(names)} names.")

        class_names, unknown_index, runtime, _predict_fn = names, idx, rt, fn
        model_error = None
        log.info("Model loaded (%s, CPU). Classes: %s", rt, names)
    except Exception as exc:
        model_error = f"{type(exc).__name__}: {exc}"
        log.exception("Model failed to load")
    finally:
        gc.collect()


load_model()

# ---------------------------------------------------------------------------
# App - only /, /predict and /health (API docs pages are turned off)
# ---------------------------------------------------------------------------
app = FastAPI(title="AI Animal Classifier", docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(HTTPException)
async def http_error(request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.exception_handler(Exception)
async def unexpected_error(request, exc: Exception):
    log.exception("Unexpected error")
    return JSONResponse(status_code=500, content={"error": "Prediction failed. Please try again."})


def preprocess(image_bytes: bytes) -> np.ndarray:
    """RGB, 260x260, float32, pixel values 0-255 (EfficientNet rescales inside the model)."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.format not in ALLOWED_FORMATS:
            raise HTTPException(400, "Please upload a JPG, JPEG, PNG or WEBP image.")
        # For big JPEGs, decode at a reduced size first to save RAM.
        img.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image resolution is too large.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(400, "The file is not a valid image.")
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)


@app.get("/", include_in_schema=False)
def home():
    if not os.path.exists(FRONTEND_PATH):
        raise HTTPException(404, "frontend/index.html not found.")
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def health():
    if _predict_fn is None:
        return JSONResponse(status_code=503, content={"status": "error", "detail": model_error})
    return {"status": "ok", "runtime": runtime, "device": "CPU", "classes": class_names}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if _predict_fn is None:
        raise HTTPException(503, "The model is not loaded on the server.")

    # Uploads wait on disk (python-multipart spools them), and only one request
    # at a time reads, decodes and predicts, so RAM use stays flat under load.
    if not predict_lock.acquire(timeout=QUEUE_WAIT_SECONDS):
        raise HTTPException(503, "The server is busy. Please try again in a moment.")
    try:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(400, "The uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image must be smaller than 10 MB.")
        x = preprocess(data)
        del data
        probs = _predict_fn(x)
    finally:
        predict_lock.release()

    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    unknown_score = float(probs[unknown_index])

    if idx == unknown_index or unknown_score >= UNKNOWN_THRESHOLD:
        status, label = "unknown", "Unknown Animal"
        message = "This image is not recognized as one of the supported animals."
    elif confidence >= KNOWN_THRESHOLD:
        status, label = "known", class_names[idx].capitalize()
        message = "Supported animal identified."
    else:
        status, label = "uncertain", "Low Confidence – Human Review Recommended"
        message = f"Best guess is {class_names[idx].capitalize()}, but the confidence is low."

    return {
        "status": status,
        "label": label,
        "predicted_class": class_names[idx],
        "confidence": round(confidence * 100, 2),
        "unknown_score": round(unknown_score * 100, 2),
        "message": message,
    }
