import numpy as np
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model('vgg_19tl_model.keras')

# Class dictionary: mapping indices to class names
class_dict = {
    0: 'Tomato___Bacterial_spot',
    1: 'Tomato___Early_blight',
    2: 'Tomato___Late_blight',
    3: 'Tomato___Leaf_Mold',
    4: 'Tomato___Septoria_leaf_spot',
    5: 'Tomato___Spider_mites Two-spotted_spider_mite',
    6: 'Tomato___Target_Spot',
    7: 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    8: 'Tomato___Tomato_mosaic_virus',
    9: 'Tomato___healthy'
}

# Function to preprocess the image for prediction
def preprocess_image(image_path, target_size=(128, 128)):
    img = image.load_img(image_path, target_size=target_size)  # Load and resize the image
    img_array = image.img_to_array(img)  # Convert the image to an array
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize the image
    return img_array

# Function to predict the class of an image
def predict_image(image_path):
    # Preprocess the image
    img_array = preprocess_image(image_path)

    # Get predictions from the model
    predictions = model.predict(img_array)

    # Get the class with the highest probability
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = class_dict[predicted_class_index]  # Map to the class name

    # Display the predicted class and the probability
    predicted_probability = np.max(predictions[0])
    print(f"Predicted Class: {predicted_class_name}")
    print(f"Prediction Probability: {predicted_probability * 100:.2f}%")

    # Optionally, show the image
    img = image.load_img(image_path)
    plt.imshow(img)
    plt.title(f"Prediction: {predicted_class_name} ({predicted_probability * 100:.2f}%)")
    plt.axis('off')
    plt.show()

# Example: Test the function with a new image
image_path = "dataset\\valid\\Tomato___Late_blight\\2e8f61d8-0d5d-46e3-a597-ede96855a4fe___RS_Late.B 5352_flipLR.JPG"  # Replace with your image path
predict_image(image_path)
