/**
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
