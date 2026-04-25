"""
Flask Backend — Plant Disease Prediction API
=============================================
Routes:
  GET  /          → Serve frontend
  POST /predict   → Accept image, return prediction + confidence + treatment
"""

from flask import Flask, request, jsonify, render_template
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import json
import io
import base64

app = Flask(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "./model.pth"
CLASSES_PATH = "./classes.json"
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# DISEASE INFO — Hardcoded treatment suggestions
# This is the feature that makes it a decision-support tool
# ─────────────────────────────────────────────
DISEASE_INFO = {
    "Tomato__Early_blight": {
        "display_name": "Tomato Early Blight",
        "description": "Fungal disease causing dark brown spots with concentric rings on leaves.",
        "severity": "Medium",
        "treatment": [
            "Remove and destroy infected leaves immediately",
            "Apply copper-based fungicide every 7–10 days",
            "Avoid overhead watering — water at the base"
        ],
        "color": "#e67e22"  # orange
    },
    "Tomato_healthy": {
        "display_name": "Tomato — Healthy",
        "description": "No disease detected. The leaf appears healthy.",
        "severity": "None",
        "treatment": [
            "Maintain regular watering schedule",
            "Ensure proper sunlight exposure",
            "Monitor regularly for early signs of disease"
        ],
        "color": "#27ae60"  # green
    },
    "Potato___Early_blight": {
        "display_name": "Potato Early Blight",
        "description": "Fungal disease causing dark lesions on older leaves, reducing yield.",
        "severity": "Medium",
        "treatment": [
            "Apply chlorothalonil or mancozeb fungicide",
            "Remove heavily infected plant parts",
            "Rotate crops — avoid planting potatoes in same spot next season"
        ],
        "color": "#c0392b"  # red
    }
}

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_model(num_classes=3):
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model.to(DEVICE)

# Load class mapping: {0: "Tomato__Early_blight", 1: "Tomato_healthy", ...}
with open(CLASSES_PATH, "r") as f:
    CLASS_MAP = json.load(f)
    CLASS_MAP = {int(k): v for k, v in CLASS_MAP.items()}

model = load_model(num_classes=len(CLASS_MAP))
print(f"Model loaded. Classes: {CLASS_MAP}")

# ─────────────────────────────────────────────
# IMAGE TRANSFORM — Must match training transforms
# ─────────────────────────────────────────────
predict_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    try:
        # Read image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Transform
        tensor = predict_transform(img).unsqueeze(0).to(DEVICE)  # Add batch dim

        # Inference
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = F.softmax(outputs, dim=1)[0]  # Convert logits → probabilities

        # Get top prediction
        confidence, predicted_idx = probabilities.max(0)
        predicted_class = CLASS_MAP[predicted_idx.item()]
        confidence_pct = round(confidence.item() * 100, 2)

        # Get all class probabilities for display
        all_probs = {
            CLASS_MAP[i]: round(probabilities[i].item() * 100, 2)
            for i in range(len(CLASS_MAP))
        }

        # Get disease info
        info = DISEASE_INFO.get(predicted_class, {})

        return jsonify({
            "prediction": predicted_class,
            "display_name": info.get("display_name", predicted_class),
            "confidence": confidence_pct,
            "severity": info.get("severity", "Unknown"),
            "description": info.get("description", ""),
            "treatment": info.get("treatment", []),
            "color": info.get("color", "#3498db"),
            "all_probabilities": all_probs
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)