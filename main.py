import tensorflow as tf
import numpy as np
import os

# Set base directory to the script's folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cat_dog_model.keras")

# Load trained CNN model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

def predict_image(image_filename):
    image_path = os.path.join(BASE_DIR, image_filename) if not os.path.isabs(image_filename) else image_filename
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)
    score = prediction[0][0]
    label = "Dog" if score > 0.5 else "Cat"
    print(f"Image '{image_filename}' -> Prediction: {label} (confidence score: {score:.4f})")

if __name__ == "__main__":
    # Test on Cat and Dog images
    test_images = ["cat_test.jpg", "dog_test.jpg"]
    for img_filename in test_images:
        predict_image(img_filename)