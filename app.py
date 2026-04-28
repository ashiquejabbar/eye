import os
import logging
import numpy as np
from flask import Flask, Blueprint, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Create Blueprint with /eyedetection prefix
eye_bp = Blueprint('eye', __name__,
                   template_folder='templates',
                   static_folder='static',
                   static_url_path='/static')

# Load Model
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "eye_disease_model.h5")
logging.info(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)
logging.info("Model loaded successfully!")
CATEGORIES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@eye_bp.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Process Image
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            # Make Prediction
            prediction = model.predict(img_array)
            result = CATEGORIES[np.argmax(prediction)]

            logging.info(f"Prediction: {result}")

            img_url = url_for('eye.static', filename='uploads/' + file.filename)
            return render_template("result.html", result=result, img_path=img_url)

    return render_template("index.html")


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.register_blueprint(eye_bp, url_prefix='/eyedetection')

if __name__ == "__main__":
    logging.info("Starting Flask app...")
    app.run(debug=True)
