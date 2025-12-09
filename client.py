import requests
import os

# 🔗 Flask server endpoint
SERVER_URL = "http://127.0.0.1:5001/predict"

# ✅ Predefined 9 image paths (change these to your actual image files)
valid_image_paths = {
    "early1": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0a8a68ee-f587-4dea-beec-79d02e7d3fa4___RS_Early.B 8461.JPG",
    "early2": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0a0744dc-8486-4fbb-a44b-4d63e6db6197___RS_Early.B 7575.JPG",
    "early3": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0d2e2971-f1c9-4278-b35c-91dd8a22a64d___RS_Early.B 7581.JPG",
    "late1": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/00b1f292-23dd-44d4-aad3-c1ffb6a6ad5a___RS_LB 4479.JPG",
    "late2": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0b092cda-db8c-489d-8c46-23ac3835310d___RS_LB 4480.JPG",
    "late3": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0eb24a67-a174-43db-86c7-cca8795942a2___RS_LB 4722.JPG",
    "healthy1": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0b3e5032-8ae8-49ac-8157-a1cac3df01dd___RS_HL 1817.JPG",
    "healthy2": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/0be9d721-82f5-42c3-b535-7494afe01dbe___RS_HL 1814.JPG",
    "healthy3": "C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/images/00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG"
}

# 🔘 Choose a single image key from the list above
# Example: image_key = "early1"
image_key = "late2"  # ⬅️ change this as needed

# ✔ Check if image key is valid
if image_key not in valid_image_paths:
    print(f"❌ Invalid image key. Choose one of: {list(valid_image_paths.keys())}")
    exit()

image_path = valid_image_paths[image_key]

# ✔ Check if the file exists
if not os.path.exists(image_path):
    print(f"❌ Image file does not exist: {image_path}")
    exit()

# 📤 Upload image to Flask server
with open(image_path, "rb") as img_file:
    files = {"image": img_file}
    try:
        response = requests.post(SERVER_URL, files=files)
        response.raise_for_status()
        result = response.json()

        print(f"\n🖼️ Image: {os.path.basename(image_path)}")
        print(f"✅ Predicted Label: {result['label']}")
        print(f"🔍 Confidence     : {result['confidence']:.4f}\n")

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
