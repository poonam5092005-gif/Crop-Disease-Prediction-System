import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("model/plant_disease_model.keras")

# Image path
img_path = input("Enter image path: ").strip('"')

# Load image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)
predicted_class = np.argmax(prediction)
import os

class_names = sorted(os.listdir("dataset/New Plant Diseases Dataset(Augmented)/train"))

print("Predicted Disease:", class_names[predicted_class])
# print("Predicted Class Index:", predicted_class)