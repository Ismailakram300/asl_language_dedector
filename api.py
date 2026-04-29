from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model
model = load_model("asl_model.h5")

IMG_SIZE = 224

labels = [
"A","B","C","D","E","F","G","H","I","J",
"K","L","M","N","O","P","Q","R","S","T",
"U","V","W","X","Y","Z","SPACE","DELETE","NOTHING"
]

def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    image = Image.open(file).convert("RGB")
    processed = preprocess_image(image)

    prediction = model.predict(processed)
    class_id = np.argmax(prediction)
    label = labels[class_id]
    confidence = float(np.max(prediction))

    if confidence < 0.7:
        label = "Follow Instruction"
    return jsonify({
        "prediction": label,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)