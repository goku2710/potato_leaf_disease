from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

model = load_model('C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/models/plant_disease_recog_model_pwp.keras')  # Or .keras/.h5 depending on your actual model
labels = ['Early_Blight', 'Late_Blight', 'Healthy']  # Adjust if different

def preprocess(img_path):
    img = Image.open(img_path).resize((160, 160))  # Match model's input
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

image = preprocess('C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/uploadimages/temp_8dc0f76b59e8489485844915523a1cf3_0a47f32c-1724-4c8d-bfe4-986cedd3587b___RS_Early.B 8001.JPG')  # Use a known diseased image
pred = model.predict(image)
print("Raw prediction:", pred)
print("Label:", labels[np.argmax(pred)])
