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
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 503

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


MODEL_PATH = os.environ.get(
    'MODEL_PATH',
    'results/ResNetTransferLearning/ResNetTransferLearning_final.pth'
)


def init_model():
    global model
    if os.path.exists(MODEL_PATH):
        print(f"[init] Loading model from {MODEL_PATH}")
        model = load_model(MODEL_PATH)
        print("[init] Model loaded successfully")
    else:
        print(f"[init] Model not found at {MODEL_PATH}")
        print("[init] /predict 接口暂不可用，请先训练模型或上传权重")


if __name__ == '__main__':
    init_model()
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)