"""
Train MobileNetV2 model for fruit freshness classification
6 classes: fresh/rotten x apple/banana/strawberry
Optimized for browser deployment with TensorFlow.js
"""
import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
import matplotlib.pyplot as plt

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 16  # Smaller batch for small dataset
EPOCHS = 50
LEARNING_RATE = 0.001
FINE_TUNE_EPOCHS = 30
FINE_TUNE_LR = 0.0001
NUM_CLASSES = 6

# Class names (must match folder names in train/val/test)
CLASS_NAMES = [
    'fresh_apple',
    'fresh_banana',
    'fresh_strawberry',
    'rotten_apple',
    'rotten_banana',
    'rotten_strawberry',
]

# Paths
BASE_DIR = Path(__file__).parent.parent
TRAIN_DIR = BASE_DIR / "data" / "train"
VAL_DIR = BASE_DIR / "data" / "val"
TEST_DIR = BASE_DIR / "data" / "test"
MODELS_DIR = BASE_DIR / "models"
WEB_EXPORT_DIR = BASE_DIR / "web_export"


def create_data_generators():
    """Create data generators with augmentation for 6 classes"""
    print("Creating data generators...")

    # Heavy augmentation to compensate for small dataset
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.7, 1.3],
        channel_shift_range=30,
        fill_mode='nearest'
    )

    # Validation/Test - only rescale
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    test_generator = val_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    print(f"\nClass indices: {train_generator.class_indices}")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples: {test_generator.samples}")

    return train_generator, val_generator, test_generator


def compute_class_weights(train_gen):
    """Compute class weights to handle imbalanced dataset"""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(train_gen.classes)
    weights = compute_class_weight('balanced', classes=classes, y=train_gen.classes)
    class_weights = dict(zip(classes, weights))

    print(f"\nClass weights: {class_weights}")
    return class_weights


def build_model():
    """Build MobileNetV2-based model for 6-class classification"""
    print("\nBuilding MobileNetV2 model (6 classes)...")

    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.75  # Smaller model for faster web inference
    )

    # Freeze base model initially
    base_model.trainable = False

    # Build model
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    # 6-class output
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='output')(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    return model, base_model


def train_model(model, base_model, train_gen, val_gen, class_weights):
    """Train the model in two phases"""
    print("\n" + "=" * 50)
    print("Phase 1: Training classification head (base frozen)")
    print("=" * 50)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            str(MODELS_DIR / 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Phase 1: Train only the classification head
    history1 = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    print("\n" + "=" * 50)
    print("Phase 2: Fine-tuning top layers of base model")
    print("=" * 50)

    # Unfreeze the base model for fine-tuning
    base_model.trainable = True

    # Freeze early layers, only fine-tune later layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Update checkpoint for fine-tuning
    callbacks[0] = ModelCheckpoint(
        str(MODELS_DIR / 'best_model_finetuned.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    history2 = model.fit(
        train_gen,
        epochs=FINE_TUNE_EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return history1, history2


def evaluate_model(model, test_gen):
    """Evaluate model on test set"""
    print("\n" + "=" * 50)
    print("Evaluating Model")
    print("=" * 50)

    results = model.evaluate(test_gen, verbose=1)
    print(f"\nTest Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")

    # Get predictions
    predictions = model.predict(test_gen, verbose=1)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes

    # Classification report
    from sklearn.metrics import classification_report, confusion_matrix

    print("\nClassification Report:")
    class_names = list(test_gen.class_indices.keys())
    print(classification_report(true_classes, pred_classes, target_names=class_names))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(true_classes, pred_classes)
    print(cm)

    return results[1]


def save_training_history(history1, history2, accuracy):
    """Save training history and metrics"""
    metrics = {
        'final_accuracy': float(accuracy),
        'training_date': datetime.now().isoformat(),
        'model_type': 'MobileNetV2',
        'input_size': list(IMG_SIZE),
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'classification_type': 'multi-class (6 classes)',
    }

    metrics_path = MODELS_DIR / 'training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nTraining metrics saved to: {metrics_path}")


def plot_training_history(history1, history2):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Combine histories
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']

    epochs_range = range(1, len(acc) + 1)

    # Accuracy plot
    axes[0].plot(epochs_range, acc, 'b-', label='Training')
    axes[0].plot(epochs_range, val_acc, 'r-', label='Validation')
    axes[0].axvline(x=len(history1.history['accuracy']), color='g', linestyle='--', label='Fine-tuning start')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss plot
    axes[1].plot(epochs_range, loss, 'b-', label='Training')
    axes[1].plot(epochs_range, val_loss, 'r-', label='Validation')
    axes[1].axvline(x=len(history1.history['loss']), color='g', linestyle='--', label='Fine-tuning start')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(MODELS_DIR / 'training_history.png', dpi=150)
    print(f"\nTraining plots saved to: {MODELS_DIR / 'training_history.png'}")


def main():
    print("=" * 50)
    print("Fruit Freshness Classification Training")
    print(f"Classes: {NUM_CLASSES} ({', '.join(CLASS_NAMES)})")
    print("=" * 50)

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\nGPU detected: {gpus}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("\nNo GPU detected, using CPU (training will be slower)")

    # Create data generators
    train_gen, val_gen, test_gen = create_data_generators()

    # Compute class weights for imbalanced dataset
    class_weights = compute_class_weights(train_gen)

    # Build model
    model, base_model = build_model()

    # Train
    history1, history2 = train_model(model, base_model, train_gen, val_gen, class_weights)

    # Evaluate
    accuracy = evaluate_model(model, test_gen)

    # Save metrics and plots
    save_training_history(history1, history2, accuracy)
    plot_training_history(history1, history2)

    # Save final model
    model.save(str(MODELS_DIR / 'final_model.keras'))
    print(f"\nFinal model saved to: {MODELS_DIR / 'final_model.keras'}")

    print("\n" + "=" * 50)
    print("Training Complete!")
    print(f"Final Test Accuracy: {accuracy:.2%}")
    print("=" * 50)

    return model


if __name__ == "__main__":
    model = main()
