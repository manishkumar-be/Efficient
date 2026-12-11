"""Re-create backend/Efficient_Model.tflite from backend/Efficient_Model.keras.

Run this only if you retrain and replace Efficient_Model.keras. It needs full
TensorFlow installed locally (pip install tensorflow==2.21.0), not on Render.

    python convert_to_tflite.py

The conversion keeps float32 weights (no quantization), so predictions match
the Keras model.
"""

import os

import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KERAS_PATH = os.path.join(BASE_DIR, "backend", "Efficient_Model.keras")
TFLITE_PATH = os.path.join(BASE_DIR, "backend", "Efficient_Model.tflite")

model = tf.keras.models.load_model(KERAS_PATH, compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_bytes = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_bytes)
print(f"Saved {TFLITE_PATH} ({len(tflite_bytes) / 1e6:.1f} MB)")

# Check that both models give the same output on a random 0-255 image.
x = np.random.randint(0, 256, (1, 260, 260, 3)).astype(np.float32)
keras_out = model(x, training=False).numpy()
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x)
interpreter.invoke()
tflite_out = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
print("Max difference between Keras and TFLite outputs:", float(np.abs(keras_out - tflite_out).max()))
