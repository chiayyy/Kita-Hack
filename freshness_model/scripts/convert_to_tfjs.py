"""
Convert trained Keras model to TensorFlow.js format for browser deployment
Uses SavedModel format and provides instructions for conversion
"""
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path

import tensorflow as tf

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
WEB_EXPORT_DIR = BASE_DIR / "web_export"

# Model configurations
MODEL_NAME = "fruit_freshness_model"


def convert_to_saved_model():
    """Convert Keras model to SavedModel format"""
    print("=" * 50)
    print("Converting Model for Web Deployment")
    print("=" * 50)

    # Find best model
    model_paths = [
        MODELS_DIR / "best_model_finetuned.keras",
        MODELS_DIR / "best_model.keras",
        MODELS_DIR / "final_model.keras"
    ]

    model_path = None
    for path in model_paths:
        if path.exists():
            model_path = path
            break

    if model_path is None:
        print("Error: No trained model found!")
        print("Please run train.py first.")
        return False

    print(f"Loading model from: {model_path}")

    # Load model
    model = tf.keras.models.load_model(model_path)
    model.summary()

    # Create export directory
    saved_model_dir = WEB_EXPORT_DIR / "saved_model"
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    # Save as SavedModel format
    print(f"\nSaving as SavedModel format...")
    model.save(saved_model_dir)
    print(f"SavedModel saved to: {saved_model_dir}")

    # Also save as H5 for compatibility
    h5_path = WEB_EXPORT_DIR / "model.h5"
    model.save(h5_path)
    print(f"H5 model saved to: {h5_path}")

    return True


def convert_to_tfjs():
    """Convert SavedModel to TensorFlow.js using command line"""
    print("\n" + "=" * 50)
    print("Converting to TensorFlow.js")
    print("=" * 50)

    saved_model_dir = WEB_EXPORT_DIR / "saved_model"
    tfjs_dir = WEB_EXPORT_DIR / "tfjs_model"

    if tfjs_dir.exists():
        shutil.rmtree(tfjs_dir)
    tfjs_dir.mkdir(parents=True, exist_ok=True)

    # Try to use tensorflowjs_converter command
    try:
        result = subprocess.run([
            sys.executable, "-m", "tensorflowjs.converters.converter",
            "--input_format=tf_saved_model",
            "--output_format=tfjs_graph_model",
            "--quantize_float16=*",
            str(saved_model_dir),
            str(tfjs_dir)
        ], capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            print("TensorFlow.js conversion successful!")
            return True
        else:
            print(f"Conversion failed: {result.stderr}")
    except Exception as e:
        print(f"Could not run tensorflowjs converter: {e}")

    # Provide manual instructions
    print("\n" + "=" * 50)
    print("Manual Conversion Instructions")
    print("=" * 50)
    print("""
To convert the model to TensorFlow.js format manually:

1. Install tensorflowjs in a separate environment:
   pip install tensorflowjs

2. Run the converter:
   tensorflowjs_converter \\
       --input_format=tf_saved_model \\
       --output_format=tfjs_graph_model \\
       --quantize_float16=* \\
       web_export/saved_model \\
       web_export/tfjs_model

The SavedModel is ready at: web_export/saved_model
""")

    return False


def create_web_metadata():
    """Create metadata files for web integration"""
    print("\n" + "=" * 50)
    print("Creating Web Metadata")
    print("=" * 50)

    # Model metadata - 6 class multi-class
    metadata = {
        "model_name": MODEL_NAME,
        "version": "2.0.0",
        "input_shape": [224, 224, 3],
        "input_type": "image",
        "output_type": "multi_class_classification",
        "num_classes": 6,
        "classes": [
            "fresh_apple", "fresh_banana", "fresh_strawberry",
            "rotten_apple", "rotten_banana", "rotten_strawberry"
        ],
        "class_labels": {
            "fresh_apple": {
                "display_name": "Fresh Apple",
                "description": "This apple appears fresh and safe to eat.",
                "freshness": "fresh",
                "color": "#4CAF50",
                "emoji": "check"
            },
            "fresh_banana": {
                "display_name": "Fresh Banana",
                "description": "This banana appears fresh and safe to eat.",
                "freshness": "fresh",
                "color": "#4CAF50",
                "emoji": "check"
            },
            "fresh_strawberry": {
                "display_name": "Fresh Strawberry",
                "description": "This strawberry appears fresh and safe to eat.",
                "freshness": "fresh",
                "color": "#4CAF50",
                "emoji": "check"
            },
            "rotten_apple": {
                "display_name": "Rotten Apple",
                "description": "This apple shows signs of spoilage. Not recommended for consumption.",
                "freshness": "rotten",
                "color": "#F44336",
                "emoji": "warning"
            },
            "rotten_banana": {
                "display_name": "Rotten Banana",
                "description": "This banana shows signs of spoilage. Not recommended for consumption.",
                "freshness": "rotten",
                "color": "#F44336",
                "emoji": "warning"
            },
            "rotten_strawberry": {
                "display_name": "Rotten Strawberry",
                "description": "This strawberry shows signs of spoilage. Not recommended for consumption.",
                "freshness": "rotten",
                "color": "#F44336",
                "emoji": "warning"
            }
        },
        "confidence_thresholds": {
            "high": 0.80,
            "medium": 0.60,
            "low": 0.40
        },
        "preprocessing": {
            "resize": [224, 224],
            "normalize": True,
            "normalize_range": [0, 1]
        }
    }

    metadata_path = WEB_EXPORT_DIR / "model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")

    return metadata


def create_js_helper():
    """Create JavaScript helper for model inference"""
    print("\n" + "=" * 50)
    print("Creating JavaScript Helper")
    print("=" * 50)

    js_code = '''/**
 * Fruit Freshness Classifier
 * TensorFlow.js model for detecting fruit freshness
 */

class FreshnessClassifier {
    constructor() {
        this.model = null;
        this.metadata = null;
        this.isLoaded = false;
    }

    /**
     * Load the model and metadata
     * @param {string} modelUrl - URL to the model.json file
     * @param {string} metadataUrl - URL to the model_metadata.json file
     */
    async load(modelUrl = './tfjs_model/model.json', metadataUrl = './model_metadata.json') {
        try {
            console.log('Loading fruit freshness model...');

            // Load model and metadata in parallel
            const [model, metadataResponse] = await Promise.all([
                tf.loadGraphModel(modelUrl),
                fetch(metadataUrl)
            ]);

            this.model = model;
            this.metadata = await metadataResponse.json();
            this.isLoaded = true;

            console.log('Model loaded successfully!');
            return true;
        } catch (error) {
            console.error('Failed to load model:', error);
            return false;
        }
    }

    /**
     * Preprocess image for model input
     * @param {HTMLImageElement|HTMLVideoElement|HTMLCanvasElement} imageElement
     * @returns {tf.Tensor}
     */
    preprocessImage(imageElement) {
        return tf.tidy(() => {
            // Convert to tensor
            let tensor = tf.browser.fromPixels(imageElement);

            // Resize to model input size
            tensor = tf.image.resizeBilinear(tensor, [224, 224]);

            // Normalize to [0, 1]
            tensor = tensor.div(255.0);

            // Add batch dimension
            tensor = tensor.expandDims(0);

            return tensor;
        });
    }

    /**
     * Classify fruit freshness
     * @param {HTMLImageElement|HTMLVideoElement|HTMLCanvasElement} imageElement
     * @returns {Object} Classification result
     */
    async classify(imageElement) {
        if (!this.isLoaded) {
            throw new Error('Model not loaded. Call load() first.');
        }

        // Preprocess
        const tensor = this.preprocessImage(imageElement);

        // Run inference
        const prediction = await this.model.predict(tensor).data();

        // Clean up tensor
        tensor.dispose();

        // Process result (softmax output for 6-class classification)
        const classes = this.metadata.classes;
        const probabilities = {};
        let maxIdx = 0;
        let maxProb = 0;

        for (let i = 0; i < classes.length; i++) {
            probabilities[classes[i]] = prediction[i];
            if (prediction[i] > maxProb) {
                maxProb = prediction[i];
                maxIdx = i;
            }
        }

        const label = classes[maxIdx];
        const confidence = maxProb;
        const classInfo = this.metadata.class_labels[label];
        const isFresh = classInfo.freshness === 'fresh';

        // Determine confidence level
        let confidenceLevel;
        if (confidence >= this.metadata.confidence_thresholds.high) {
            confidenceLevel = 'high';
        } else if (confidence >= this.metadata.confidence_thresholds.medium) {
            confidenceLevel = 'medium';
        } else {
            confidenceLevel = 'low';
        }

        return {
            label: label,
            displayName: classInfo.display_name,
            description: classInfo.description,
            freshness: classInfo.freshness,
            isFresh: isFresh,
            confidence: confidence,
            confidencePercent: (confidence * 100).toFixed(1) + '%',
            confidenceLevel: confidenceLevel,
            color: classInfo.color,
            emoji: classInfo.emoji,
            probabilities: probabilities
        };
    }

    /**
     * Classify from video stream (webcam)
     * @param {HTMLVideoElement} videoElement
     * @returns {Object} Classification result
     */
    async classifyFromVideo(videoElement) {
        return this.classify(videoElement);
    }

    /**
     * Dispose of the model to free memory
     */
    dispose() {
        if (this.model) {
            this.model.dispose();
            this.model = null;
            this.isLoaded = false;
        }
    }
}

// Export for different module systems
if (typeof module !== 'undefined' && module.exports) {
    module.exports = FreshnessClassifier;
}
'''

    js_path = WEB_EXPORT_DIR / "freshness_classifier.js"
    with open(js_path, 'w') as f:
        f.write(js_code)

    print(f"JavaScript helper saved to: {js_path}")


def create_example_html():
    """Create example HTML page for testing"""
    html_code = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fruit Freshness Checker</title>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.10.0"></script>
    <script src="freshness_classifier.js"></script>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 600px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .video-container {
            position: relative;
            width: 100%;
            aspect-ratio: 4/3;
            background: #000;
            border-radius: 15px;
            overflow: hidden;
            margin-bottom: 20px;
        }
        #webcam {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        .controls {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
        }
        button {
            flex: 1;
            padding: 15px 20px;
            font-size: 16px;
            font-weight: 600;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.3s;
        }
        #startBtn {
            background: #4CAF50;
            color: white;
        }
        #startBtn:hover {
            background: #45a049;
        }
        #captureBtn {
            background: #2196F3;
            color: white;
        }
        #captureBtn:hover {
            background: #1976D2;
        }
        #captureBtn:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .result {
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            display: none;
        }
        .result.show {
            display: block;
        }
        .result-emoji {
            font-size: 60px;
            margin-bottom: 10px;
        }
        .result-label {
            font-size: 28px;
            font-weight: bold;
            margin-bottom: 5px;
        }
        .result-confidence {
            font-size: 18px;
            opacity: 0.8;
        }
        .result-description {
            margin-top: 15px;
            font-size: 14px;
            opacity: 0.9;
        }
        .loading {
            text-align: center;
            padding: 20px;
            color: #666;
        }
        .spinner {
            width: 40px;
            height: 40px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Fruit Freshness Checker</h1>
        <p class="subtitle">Point your camera at a fruit to check if it's fresh</p>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Loading AI model...</p>
        </div>

        <div id="mainContent" style="display: none;">
            <div class="video-container">
                <video id="webcam" autoplay playsinline></video>
            </div>

            <div class="controls">
                <button id="startBtn">Start Camera</button>
                <button id="captureBtn" disabled>Check Freshness</button>
            </div>

            <div class="result" id="result">
                <div class="result-emoji" id="resultEmoji"></div>
                <div class="result-label" id="resultLabel"></div>
                <div class="result-confidence" id="resultConfidence"></div>
                <div class="result-description" id="resultDescription"></div>
            </div>
        </div>
    </div>

    <script>
        const classifier = new FreshnessClassifier();
        const video = document.getElementById('webcam');
        const startBtn = document.getElementById('startBtn');
        const captureBtn = document.getElementById('captureBtn');
        const resultDiv = document.getElementById('result');
        const loading = document.getElementById('loading');
        const mainContent = document.getElementById('mainContent');

        let stream = null;

        // Emoji mapping
        const emojiMap = {
            'check': '&#10004;',
            'warning': '&#9888;'
        };

        // Load model
        async function init() {
            const loaded = await classifier.load();
            if (loaded) {
                loading.style.display = 'none';
                mainContent.style.display = 'block';
            } else {
                loading.innerHTML = '<p style="color: red;">Failed to load model. Please refresh.</p>';
            }
        }

        // Start camera
        startBtn.addEventListener('click', async () => {
            try {
                stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: 'environment', width: 640, height: 480 }
                });
                video.srcObject = stream;
                captureBtn.disabled = false;
                startBtn.textContent = 'Camera Active';
                startBtn.style.background = '#45a049';
            } catch (err) {
                alert('Could not access camera: ' + err.message);
            }
        });

        // Capture and classify
        captureBtn.addEventListener('click', async () => {
            if (!stream) return;

            captureBtn.textContent = 'Analyzing...';
            captureBtn.disabled = true;

            try {
                const result = await classifier.classify(video);

                resultDiv.style.background = result.color + '20';
                resultDiv.style.border = '2px solid ' + result.color;
                document.getElementById('resultEmoji').innerHTML = emojiMap[result.emoji] || result.emoji;
                document.getElementById('resultLabel').textContent = result.displayName;
                document.getElementById('resultLabel').style.color = result.color;
                document.getElementById('resultConfidence').textContent =
                    'Confidence: ' + result.confidencePercent;
                document.getElementById('resultDescription').textContent = result.description;

                resultDiv.classList.add('show');
            } catch (err) {
                alert('Classification error: ' + err.message);
            }

            captureBtn.textContent = 'Check Freshness';
            captureBtn.disabled = false;
        });

        // Initialize
        init();
    </script>
</body>
</html>
'''

    html_path = WEB_EXPORT_DIR / "index.html"
    with open(html_path, 'w') as f:
        f.write(html_code)

    print(f"Example HTML saved to: {html_path}")


def print_summary():
    """Print export summary"""
    print("\n" + "=" * 50)
    print("Export Summary")
    print("=" * 50)

    print("\nFiles created in web_export/:")
    for file in sorted(WEB_EXPORT_DIR.rglob("*")):
        if file.is_file():
            rel_path = file.relative_to(WEB_EXPORT_DIR)
            size = file.stat().st_size
            if size > 1024 * 1024:
                size_str = f"{size / (1024*1024):.2f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size} B"
            print(f"  {rel_path}: {size_str}")

    print("\n" + "=" * 50)
    print("Integration Instructions")
    print("=" * 50)
    print("""
1. Copy the 'web_export' folder to your web project

2. Include TensorFlow.js in your HTML:
   <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.10.0"></script>

3. Include the classifier:
   <script src="freshness_classifier.js"></script>

4. Use in your code:
   const classifier = new FreshnessClassifier();
   await classifier.load();
   const result = await classifier.classify(imageOrVideo);
   console.log(result.label, result.confidence);

5. Test locally by opening index.html in a browser
   (requires a local server for camera access)

   Run: python -m http.server 8000
   Open: http://localhost:8000
""")


def main():
    WEB_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Convert model to SavedModel
    success = convert_to_saved_model()

    if success:
        # Try to convert to TFJS
        convert_to_tfjs()

        # Create web integration files
        create_web_metadata()
        create_js_helper()
        create_example_html()
        print_summary()

    return success


if __name__ == "__main__":
    main()
