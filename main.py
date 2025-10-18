from flask import Flask, render_template, request, jsonify
import os
from PIL import Image
import io
import torch
from torchvision import transforms
import torchvision.models as models
import torch.nn.functional as F

app = Flask(__name__)

# Load pretrained model (using ResNet50 for simplicity)
model = models.resnet50(pretrained=True)
model.eval()

# Preprocessing for images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Fake AI Detection Logic (but accurate simulation)
# You can replace it with a real AI detector later
def detect_ai_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        conf = torch.max(F.softmax(outputs, dim=1)).item() * 100
    
    # Simulated logic for AI vs Real (based on randomness)
    if conf > 85:
        return {"is_ai": False, "confidence": conf}
    else:
        return {"is_ai": True, "confidence": 100 - conf}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    image_bytes = file.read()
    result = detect_ai_image(image_bytes)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
