import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'libs'))
import json
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
from sklearn.ensemble import RandomForestClassifier
app = Flask(__name__)
CORS(app)
CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
def load_model(model_path):
    model = joblib.load(model_path)
    return model
def preprocess_image(image):
    image = image.convert('L').resize((64, 64))
    image_array = np.array(image).flatten() / 255.0
    return image_array.reshape(1, -1)
model = None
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
        image = Image.open(file.stream)
        image_array = preprocess_image(image)
        prediction = model.predict(image_array)[0]
        probabilities = model.predict_proba(image_array)[0]
        result = {
            'predicted_class': CLASSES[prediction],
            'confidence': float(probabilities[prediction]),
            'all_probabilities': {
                cls: float(probabilities[i]) for i, cls in enumerate(CLASSES)
            }
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    if 'files' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    files = request.files.getlist('files')
    results = []
    for file in files:
        if file.filename == '':
            continue
        try:
            image = Image.open(file.stream)
            image_array = preprocess_image(image)
            prediction = model.predict(image_array)[0]
            probabilities = model.predict_proba(image_array)[0]
            results.append({
                'filename': file.filename,
                'predicted_class': CLASSES[prediction],
                'confidence': float(probabilities[prediction]),
                'all_probabilities': {
                    cls: float(probabilities[i]) for i, cls in enumerate(CLASSES)
                }
            })
        except Exception as e:
            results.append({
                'filename': file.filename,
                'error': str(e)
            })
    return jsonify({'results': results, 'total': len(results), 'success': len([r for r in results if 'error' not in r])})
if __name__ == '__main__':
    model_path = 'results/RandomForest/model.pkl'
    if not os.path.exists(model_path):
        print(f"模型未找到，创建模拟模型...")
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        X_dummy = np.random.rand(100, 4096)
        y_dummy = np.random.randint(0, 6, 100)
        model.fit(X_dummy, y_dummy)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        print(f"模拟模型已保存到 {model_path}")
    print(f"加载模型从 {model_path}")
    model = load_model(model_path)
    print("模型加载成功")
    app.run(host='0.0.0.0', port=5001, debug=True)