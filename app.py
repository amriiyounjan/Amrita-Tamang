from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model for all three classes
model = load_model("best_vgg16_model.h5")  # Make sure this file exists

# Classes in the same order as during training
class_names = ["Dental Caries", "Healthy", "Periodontal Disease"]

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template("index.html", result="No file part in request")
    file = request.files['file']
    if file.filename == '':
        return render_template("index.html", result="No file selected")

    # Save uploaded image
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Load and preprocess image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array)[0]  # first batch
    class_index = np.argmax(prediction)
    result = class_names[class_index]

    # Show probabilities for all classes
    probabilities = {class_names[i]: f"{prediction[i]*100:.2f}%" for i in range(len(class_names))}

    return render_template("index.html", result=result, probabilities=probabilities, image_path=filepath)

if __name__ == "__main__":
    app.run(debug=True)
