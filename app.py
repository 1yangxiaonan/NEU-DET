import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'libs'))
import json
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS


app = Flask(__name__)
CORS(app)


CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(model_path):
    from models import ResNetTransferLearning
    model = ResNetTransferLearning(num_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()
    return model


model = None
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        image = Image.open(file.stream).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        result = {
            'predicted_class': CLASSES[predicted.item()],
            'confidence': float(probabilities[0][predicted.item()]),
            'all_probabilities': {
                cls: float(probabilities[0][i]) for i, cls in enumerate(CLASSES)
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


if __name__ == '__main__':
    model_path = 'results/ResNetTransferLearning/ResNetTransferLearning_final.pth'
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        model = load_model(model_path)
        print("Model loaded successfully")
    else:
        print(f"Model not found at {model_path}")
        print("Please run train.py first to train the model")
    
    app.run(host='0.0.0.0', port=5000, debug=True)