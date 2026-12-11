# AI Animal Classifier

A lightweight website that identifies seven animals (cat, chicken, cow, dog, elephant, horse, sheep) with an EfficientNetB2 model trained in Google Colab, and flags anything else as **Unknown Animal**.

## Project structure

```
backend/
  app.py                   FastAPI app: /, /predict, /health
  requirements.txt
  Efficient_Model.keras    trained model (original)
  Efficient_Model.tflite   float32 TensorFlow Lite copy of the .keras model, used on the server
  class_names.json         class order from training (do not reorder)
frontend/
  index.html               the website
convert_to_tflite.py       re-creates the .tflite file if you ever retrain the .keras model
render.yaml                Render settings
```

## Why TensorFlow Lite

Measured on CPU with Python 3.12:

| Runtime | RAM after startup | Peak RAM, 20 large uploads at once |
|---|---|---|
| Full TensorFlow (`tensorflow-cpu`) + `.keras` | ~720 MB (import alone ~580 MB) | ~910 MB |
| TensorFlow Lite (`ai-edge-litert`) + `.tflite` | ~140 MB | ~230 MB |

Full TensorFlow cannot fit in Render's 512 MB free instance, whatever the CPU/GPU settings. The `.tflite` file has the same architecture and float32 weights as the `.keras` model (no retraining, no quantization). On the test images its scores matched the Keras model to within 0.000002.

To use full TensorFlow instead (needs a 2 GB instance), replace `ai-edge-litert==2.4.1` with `tensorflow-cpu==2.21.0` in `backend/requirements.txt`. `app.py` switches to the `.keras` model automatically.

## Prediction rules

| Result shown | Rule |
|---|---|
| Animal name + confidence | top class is an animal with confidence ≥ 80% |
| Unknown Animal | top class is `Unknown`, or Unknown score ≥ 50% |
| Low Confidence – Human Review Recommended | top class is an animal with confidence below 80% |

Thresholds can be changed with the `KNOWN_THRESHOLD` and `UNKNOWN_THRESHOLD` environment variables.

## Run locally

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload
```

Open http://127.0.0.1:8000

## Deploy on Render

- Build command: `pip install -r backend/requirements.txt`
- Start command: `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`
- Root directory: leave empty
- Environment variable: `PYTHON_VERSION` = `3.12.8`
- Health check path: `/health`

(If your service's Root Directory is set to `backend`, use `pip install -r requirements.txt` and `uvicorn app:app --host 0.0.0.0 --port $PORT` instead. Both setups work.)

Free instances sleep after 15 minutes without traffic, so the first request after that is slow. Predictions run one at a time to keep memory steady; with 0.1 CPU each one takes a few seconds, so many users at once will queue.
