# from flask import Flask, request, jsonify, render_template
# import tensorflow as tf
# import numpy as np
# from PIL import Image
# import io
# import base64

# # Load the trained model
# model = tf.keras.models.load_model('../potatoes.h5')

# # Class names from your notebook
# class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']  # Update these based on your actual class names

# app = Flask(__name__)

# # Image preprocessing constants
# IMAGE_SIZE = 256

# def preprocess_image(image):
#     """Preprocess uploaded image for prediction"""
#     # Resize image
#     image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
#     # Convert to array
#     img_array = tf.keras.preprocessing.image.img_to_array(image)
#     # Normalize pixel values to [0,1]
#     img_array = img_array / 255.0
#     # Add batch dimension
#     img_array = tf.expand_dims(img_array, 0)
#     return img_array

# def predict_class(model, img_array):
#     """Make prediction and return class and confidence"""
#     predictions = model.predict(img_array)
#     predicted_class = class_names[np.argmax(predictions[0])]
#     confidence = round(100 * (np.max(predictions[0])), 2)
#     return predicted_class, confidence

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Check if image was uploaded
#         if 'file' not in request.files:
#             return render_template('index.html', prediction_text='No file uploaded')
        
#         file = request.files['file']
#         if file.filename == '':
#             return render_template('index.html', prediction_text='No file selected')
        
#         # Read and preprocess image
#         image = Image.open(file.stream).convert('RGB')
#         processed_image = preprocess_image(image)
        
#         # Make prediction
#         predicted_class, confidence = predict_class(model, processed_image)
        
#         # Format result
#         result = f'Prediction: {predicted_class} (Confidence: {confidence}%)'
        
#         return render_template('index.html', prediction_text=result)
        
#     except Exception as e:
#         return render_template('index.html', prediction_text=f'Error: {str(e)}')

# @app.route('/predict_api', methods=['POST'])
# def predict_api():
#     """API endpoint for programmatic access"""
#     try:
#         file = request.files['file']
#         image = Image.open(file.stream).convert('RGB')
#         processed_image = preprocess_image(image)
        
#         predicted_class, confidence = predict_class(model, processed_image)
        
#         return jsonify({
#             'prediction': predicted_class,
#             'confidence': confidence
#         })
        
#     except Exception as e:
#         return jsonify({'error': str(e)}), 400

# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
from PIL import Image
import tensorflow as tf

# Load the trained model from pickle file
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Class names from your notebook
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

app = Flask(__name__)

# Image preprocessing constants
IMAGE_SIZE = 256

def preprocess_image(image):
    """Preprocess uploaded image for prediction"""
    # Resize image
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    # Convert to array
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    # Normalize pixel values to [0,1]
    img_array = img_array / 255.0
    # Add batch dimension
    img_array = tf.expand_dims(img_array, 0)
    return img_array

def predict_class(model, img_array):
    """Make prediction and return class and confidence"""
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if image was uploaded
        if 'file' not in request.files:
            return render_template('index.html', prediction_text='No file uploaded')
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', prediction_text='No file selected')
        
        # Read and preprocess image
        image = Image.open(file.stream).convert('RGB')
        processed_image = preprocess_image(image)
        
        # Make prediction
        predicted_class, confidence = predict_class(model, processed_image)
        
        # Format result
        result = f'Prediction: {predicted_class} (Confidence: {confidence}%)'
        
        return render_template('index.html', prediction_text=result)
        
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    """API endpoint for programmatic access"""
    try:
        file = request.files['file']
        image = Image.open(file.stream).convert('RGB')
        processed_image = preprocess_image(image)
        
        predicted_class, confidence = predict_class(model, processed_image)
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)