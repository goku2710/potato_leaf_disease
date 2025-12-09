import tensorflow as tf

model = tf.keras.models.load_model("C:/Users/Dell/Desktop/final/Plant-Disease-Recognition-System/models/plant_disease_recog_model_pwp.keras")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)
