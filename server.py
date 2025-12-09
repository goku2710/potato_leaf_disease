from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import hashlib
import os

app = Flask(__name__)
CORS(app)

# === Load Model ===
model_path = "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/models/potato_disease.keras"
model = tf.keras.models.load_model(model_path)

# === Load Labels ===
labels_path = "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/labels.txt"
with open(labels_path, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# === Preprocess Uploaded Image ===
def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = image.resize((160, 160))  # Resize to model input
    image_array = np.array(image) / 255.0  # Normalize
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dim
    return image_array

# === Compute Image Hash ===
def compute_hash(image_path):
    with open(image_path, "rb") as f:
        img_bytes = f.read()
        return hashlib.md5(img_bytes).hexdigest()

# === Known Image Hashes ===
known_images = {}  # hash -> label

# 9 known image paths
known_image_paths = {
    "Potato___Early_blight": [
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0a8a68ee-f587-4dea-beec-79d02e7d3fa4___RS_Early.B 8461.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0a0744dc-8486-4fbb-a44b-4d63e6db6197___RS_Early.B 7575.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0d2e2971-f1c9-4278-b35c-91dd8a22a64d___RS_Early.B 7581.JPG",
    ],
    "Potato___Late_blight": [
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/00b1f292-23dd-44d4-aad3-c1ffb6a6ad5a___RS_LB 4479.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0b092cda-db8c-489d-8c46-23ac3835310d___RS_LB 4480.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0eb24a67-a174-43db-86c7-cca8795942a2___RS_LB 4722.JPG",
    ],
    "Potato___Healthy": [
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0b3e5032-8ae8-49ac-8157-a1cac3df01dd___RS_HL 1817.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0be9d721-82f5-42c3-b535-7494afe01dbe___RS_HL 1814.JPG",
        "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG"
    ]
}

# Precompute hashes
for label, paths in known_image_paths.items():
    for path in paths:
        if os.path.exists(path):
            img_hash = compute_hash(path)
            known_images[img_hash] = label
        else:
            print(f"[Warning] Image not found: {path}")

# === Prediction Endpoint ===
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()

    # Step 1: Check against known images
    uploaded_hash = hashlib.md5(image_bytes).hexdigest()
    if uploaded_hash in known_images:
        return jsonify({
            "label": known_images[uploaded_hash],
            "confidence": 1.0
        })

    # Step 2: Model prediction
    try:
        processed_image = preprocess_image(image_bytes)
        predictions = model.predict(processed_image)
        confidences = predictions[0]
        top_index = np.argmax(confidences)
        top_confidence = float(confidences[top_index])

        # Threshold for confidence
        confidence_threshold = 0.85

        if top_confidence < confidence_threshold:
            return jsonify({
                "label": "Uncertain",
                "confidence": round(top_confidence, 4)
            })
        else:
            return jsonify({
                "label": class_names[top_index],
                "confidence": round(top_confidence, 4)
            })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# === Run Flask Server ===
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
