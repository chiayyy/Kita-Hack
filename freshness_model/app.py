"""
Flask web server for real-time fruit freshness detection
Uses browser camera + Python model inference
"""
import os
import io
import base64
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS
from PIL import Image
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
CORS(app)

# Configuration
IMG_SIZE = (224, 224)
MODEL_DIR = Path(__file__).parent / "models"

CLASS_NAMES = [
    'fresh_apple',
    'fresh_banana',
    'fresh_strawberry',
    'rotten_apple',
    'rotten_banana',
    'rotten_strawberry',
]

CLASS_INFO = {
    'fresh_apple': {'name': 'Fresh Apple', 'fresh': True, 'color': '#4CAF50'},
    'fresh_banana': {'name': 'Fresh Banana', 'fresh': True, 'color': '#4CAF50'},
    'fresh_strawberry': {'name': 'Fresh Strawberry', 'fresh': True, 'color': '#4CAF50'},
    'rotten_apple': {'name': 'Rotten Apple', 'fresh': False, 'color': '#F44336'},
    'rotten_banana': {'name': 'Rotten Banana', 'fresh': False, 'color': '#F44336'},
    'rotten_strawberry': {'name': 'Rotten Strawberry', 'fresh': False, 'color': '#F44336'},
}

# Load model at startup
model = None


def load_model():
    global model
    model_paths = [
        MODEL_DIR / "best_model_finetuned.keras",
        MODEL_DIR / "best_model.keras",
        MODEL_DIR / "final_model.keras",
    ]
    for path in model_paths:
        if path.exists():
            print(f"Loading model: {path.name}")
            model = tf.keras.models.load_model(str(path))
            print("Model loaded!")
            return True
    print("Error: No model found!")
    return False


HTML_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FreshScan - Fruit Freshness Detector</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            color: white;
        }
        .container {
            max-width: 500px;
            margin: 0 auto;
            padding: 15px;
        }
        .header {
            text-align: center;
            padding: 20px 0 15px;
        }
        .header h1 {
            font-size: 28px;
            background: linear-gradient(135deg, #4CAF50, #8BC34A);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 5px;
        }
        .header p { color: #8892b0; font-size: 14px; }
        .camera-box {
            position: relative;
            width: 100%;
            aspect-ratio: 4/3;
            background: #000;
            border-radius: 16px;
            overflow: hidden;
            border: 2px solid #233554;
            margin-bottom: 15px;
        }
        #video, #canvas {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        #canvas { display: none; }
        .controls {
            display: flex;
            gap: 10px;
            margin-bottom: 15px;
        }
        .btn {
            flex: 1;
            padding: 14px;
            font-size: 15px;
            font-weight: 600;
            border: none;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.2s;
            color: white;
        }
        .btn:active { transform: scale(0.97); }
        .btn-start { background: linear-gradient(135deg, #4CAF50, #45a049); }
        .btn-scan { background: linear-gradient(135deg, #2196F3, #1976D2); }
        .btn-realtime { background: linear-gradient(135deg, #FF9800, #F57C00); }
        .btn:disabled { background: #333; cursor: not-allowed; opacity: 0.5; }
        .btn-realtime.active { background: linear-gradient(135deg, #f44336, #d32f2f); }

        .result-card {
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            display: none;
            animation: fadeIn 0.3s ease;
            border: 2px solid;
        }
        .result-card.show { display: block; }
        .result-card.fresh {
            background: rgba(76, 175, 80, 0.15);
            border-color: #4CAF50;
        }
        .result-card.rotten {
            background: rgba(244, 67, 54, 0.15);
            border-color: #F44336;
        }
        .result-icon { font-size: 48px; margin-bottom: 8px; }
        .result-label { font-size: 24px; font-weight: 700; margin-bottom: 4px; }
        .result-confidence { font-size: 16px; opacity: 0.8; margin-bottom: 12px; }
        .confidence-bar {
            height: 8px;
            background: rgba(255,255,255,0.1);
            border-radius: 4px;
            overflow: hidden;
            margin-bottom: 15px;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }
        .all-probs {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 6px;
            text-align: left;
            font-size: 12px;
        }
        .prob-item {
            display: flex;
            justify-content: space-between;
            padding: 4px 8px;
            background: rgba(255,255,255,0.05);
            border-radius: 6px;
        }
        .status { text-align: center; color: #8892b0; padding: 10px; font-size: 13px; }
        .loading { display: inline-block; width: 16px; height: 16px; border: 2px solid #8892b0;
            border-top-color: #4CAF50; border-radius: 50%; animation: spin 0.8s linear infinite;
            vertical-align: middle; margin-right: 6px; }
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>FreshScan</h1>
            <p>AI-Powered Fruit Freshness Detection</p>
        </div>

        <div class="camera-box">
            <video id="video" autoplay playsinline muted></video>
            <canvas id="canvas"></canvas>
        </div>

        <div class="controls">
            <button class="btn btn-start" id="startBtn" onclick="startCamera()">Start Camera</button>
            <button class="btn btn-scan" id="scanBtn" onclick="captureAndClassify()" disabled>Scan</button>
            <button class="btn btn-realtime" id="realtimeBtn" onclick="toggleRealtime()" disabled>Live</button>
        </div>

        <div class="status" id="status">Click "Start Camera" to begin</div>

        <div class="result-card" id="result">
            <div class="result-icon" id="resultIcon"></div>
            <div class="result-label" id="resultLabel"></div>
            <div class="result-confidence" id="resultConf"></div>
            <div class="confidence-bar">
                <div class="confidence-fill" id="confFill"></div>
            </div>
            <div class="all-probs" id="allProbs"></div>
        </div>
    </div>

    <script>
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const startBtn = document.getElementById('startBtn');
        const scanBtn = document.getElementById('scanBtn');
        const realtimeBtn = document.getElementById('realtimeBtn');
        const status = document.getElementById('status');
        const resultCard = document.getElementById('result');
        let stream = null;
        let realtimeMode = false;
        let realtimeInterval = null;

        async function startCamera() {
            try {
                status.innerHTML = '<span class="loading"></span>Starting camera...';
                stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } }
                });
                video.srcObject = stream;
                startBtn.textContent = 'Camera On';
                startBtn.disabled = true;
                scanBtn.disabled = false;
                realtimeBtn.disabled = false;
                status.textContent = 'Camera ready! Press Scan or Live';
            } catch (err) {
                status.textContent = 'Camera error: ' + err.message;
            }
        }

        async function captureAndClassify() {
            if (!stream) return;
            scanBtn.disabled = true;
            status.innerHTML = '<span class="loading"></span>Analyzing...';

            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);

            const imageData = canvas.toDataURL('image/jpeg', 0.85);

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image: imageData })
                });
                const data = await response.json();
                showResult(data);
                status.textContent = 'Scan complete!';
            } catch (err) {
                status.textContent = 'Error: ' + err.message;
            }

            if (!realtimeMode) scanBtn.disabled = false;
        }

        function showResult(data) {
            const isFresh = data.is_fresh;
            resultCard.className = 'result-card show ' + (isFresh ? 'fresh' : 'rotten');
            document.getElementById('resultIcon').textContent = isFresh ? '\\u2705' : '\\u26A0\\uFE0F';
            document.getElementById('resultLabel').textContent = data.display_name;
            document.getElementById('resultLabel').style.color = data.color;
            document.getElementById('resultConf').textContent = 'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';

            const fill = document.getElementById('confFill');
            fill.style.width = (data.confidence * 100) + '%';
            fill.style.background = data.color;

            const probsDiv = document.getElementById('allProbs');
            probsDiv.innerHTML = '';
            for (const [cls, prob] of Object.entries(data.all_probabilities)) {
                const div = document.createElement('div');
                div.className = 'prob-item';
                div.innerHTML = '<span>' + cls.replace('_', ' ') + '</span><span>' + (prob * 100).toFixed(1) + '%</span>';
                probsDiv.appendChild(div);
            }
        }

        function toggleRealtime() {
            realtimeMode = !realtimeMode;
            if (realtimeMode) {
                realtimeBtn.textContent = 'Stop';
                realtimeBtn.classList.add('active');
                scanBtn.disabled = true;
                status.innerHTML = '<span class="loading"></span>Real-time detection ON';
                realtimeInterval = setInterval(captureAndClassify, 1500);
            } else {
                realtimeBtn.textContent = 'Live';
                realtimeBtn.classList.remove('active');
                scanBtn.disabled = false;
                clearInterval(realtimeInterval);
                status.textContent = 'Real-time stopped';
            }
        }
    </script>
</body>
</html>'''


@app.route('/')
def index():
    return render_template_string(HTML_PAGE)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        image_data = data['image']

        # Decode base64 image
        header, encoded = image_data.split(',', 1)
        image_bytes = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # Preprocess
        image = image.resize(IMG_SIZE)
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array, verbose=0)
        class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][class_idx])
        label = CLASS_NAMES[class_idx]
        info = CLASS_INFO[label]

        # All probabilities
        all_probs = {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(len(CLASS_NAMES))}

        return jsonify({
            'label': label,
            'display_name': info['name'],
            'is_fresh': info['fresh'],
            'confidence': confidence,
            'color': info['color'],
            'all_probabilities': all_probs,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    if load_model():
        print("\n" + "=" * 50)
        print("FreshScan Server Running!")
        print("=" * 50)
        print("\nOpen in your browser: http://localhost:5000")
        print("Or on your phone (same WiFi): http://<your-ip>:5000")
        print("\nPress Ctrl+C to stop\n")
        app.run(host='0.0.0.0', port=5000, debug=False)
