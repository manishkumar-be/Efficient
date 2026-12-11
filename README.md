# AI Animal Classifier

An image-classification website that recognizes seven animals (cat, chicken, cow, dog, elephant, horse, sheep) and flags everything else as **Unknown**. It uses an ImageNet-pretrained EfficientNetB2 (frozen backbone, trained classification head), served with FastAPI and a plain HTML/CSS/JS frontend.

## Project structure

```
backend/
  app.py                 FastAPI app (API + serves the frontend)
  Efficient_Model.keras  trained model
  class_names.json       class order used at training time (do not reorder)
  requirements.txt
frontend/
  index.html             upload page
render.yaml              Render deployment config
```

## Run locally

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload
```

- Website: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## How a prediction is decided

The image is converted to RGB, resized to 260 x 260 and sent to the model with pixel values in 0–255 (Keras EfficientNet rescales internally, so there is no `/255`).

| Result | Rule |
|---|---|
| Unfamiliar Image | top class is `Unknown`, or Unknown score ≥ `UNKNOWN_THRESHOLD` (0.50) |
| Known Animal | top class is an animal with confidence ≥ `KNOWN_THRESHOLD` (0.80) |
| Need Human Review | top class is an animal with confidence below 0.80 |

Both thresholds are starting values. Tune them on held-out known and unknown images and set them as environment variables (`UNKNOWN_THRESHOLD`, `KNOWN_THRESHOLD`) without changing code. Softmax scores are not calibrated probabilities: an unfamiliar image can still get a high score for a known class.

## API

`POST /predict` with a multipart field `file` (JPG, PNG or WEBP, under 10 MB):

```json
{
  "status": "known",
  "label": "Dog",
  "predicted_class": "dog",
  "message": "Supported animal successfully identified.",
  "confidence": 96.2,
  "unknown_probability": 1.5,
  "top_predictions": [
    {"class": "dog", "confidence": 96.2},
    {"class": "cat", "confidence": 2.1},
    {"class": "Unknown", "confidence": 1.5}
  ]
}
```

(Illustrative values, not measured output.)

## Deploy on Render

Either use the included `render.yaml` (New → Blueprint → pick this repo), or create a Web Service by hand:

- Root Directory: `backend`
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Environment variable: `PYTHON_VERSION=3.12.8`

TensorFlow plus EfficientNetB2 needs several hundred MB of RAM; Render's free 512 MB instance may run out of memory, in which case pick a larger instance. If the frontend is hosted separately, set `ALLOWED_ORIGINS` to its domain and set `API_BASE` in `frontend/index.html` to the backend URL.

## Checklist before deploying

- [ ] Test all seven known animals
- [ ] Test unfamiliar animal species and unrelated objects (cars, phones, buildings)
- [ ] Test with images never used in training or validation
- [ ] Record actual test accuracy, precision, recall and F1-score
