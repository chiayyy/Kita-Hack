"""
Fruit Freshness Detection - Camera Test
Run this file from your IDE (VS Code / PyCharm)
Press 'q' to quit | SPACE to capture | 'r' for real-time mode
"""
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = (224, 224)
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

CLASS_NAMES = [
    'fresh_apple',
    'fresh_banana',
    'fresh_strawberry',
    'rotten_apple',
    'rotten_banana',
    'rotten_strawberry',
]

DISPLAY_NAMES = {
    'fresh_apple': 'Fresh Apple',
    'fresh_banana': 'Fresh Banana',
    'fresh_strawberry': 'Fresh Strawberry',
    'rotten_apple': 'Rotten Apple',
    'rotten_banana': 'Rotten Banana',
    'rotten_strawberry': 'Rotten Strawberry',
}


# ============================================================
# Load Model
# ============================================================
def load_model():
    model_paths = [
        MODEL_DIR / "best_model_finetuned.keras",
        MODEL_DIR / "best_model.keras",
        MODEL_DIR / "final_model.keras",
    ]
    for path in model_paths:
        if path.exists():
            print(f"[INFO] Loading model: {path.name}")
            model = tf.keras.models.load_model(str(path))
            print("[INFO] Model loaded successfully!")
            return model
    print("[ERROR] No model found in models/ folder!")
    sys.exit(1)


# ============================================================
# Find Camera
# ============================================================
def find_camera():
    """Try multiple camera indices and backends to find a working camera"""
    print("[INFO] Searching for camera...")

    # Try DirectShow first (Windows), then default
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]

    for backend_name, backend in backends:
        for idx in range(5):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"[INFO] Camera found! Index={idx}, Backend={backend_name}")
                    print(f"[INFO] Resolution: {frame.shape[1]}x{frame.shape[0]}")
                    return cap
                cap.release()

    # If nothing works, print help
    print("\n[ERROR] No camera detected!")
    print("=" * 50)
    print("Troubleshooting:")
    print("  1. Check if your laptop camera is enabled")
    print("     - Windows Settings > Privacy > Camera > Allow apps")
    print("  2. Close other apps using the camera (Zoom, Teams, etc.)")
    print("  3. Try restarting your laptop")
    print("  4. Check Device Manager > Cameras")
    print("=" * 50)

    # Offer image file mode instead
    print("\n[FALLBACK] No camera? You can test with image files instead.")
    print("  Place fruit images in: freshness_model/test_images/")
    test_with_images = input("  Test with image files instead? (y/n): ").strip().lower()
    if test_with_images == 'y':
        return None  # Signal to use image mode

    sys.exit(1)


# ============================================================
# Classify
# ============================================================
def classify(model, frame):
    """Classify a single frame/image"""
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    predictions = model.predict(img, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    label = CLASS_NAMES[class_idx]

    return label, confidence, predictions[0]


# ============================================================
# Draw Results on Frame
# ============================================================
def draw_overlay(frame, label, confidence, all_probs):
    h, w = frame.shape[:2]
    is_fresh = label.startswith('fresh')
    color = (0, 200, 0) if is_fresh else (0, 0, 220)
    display_name = DISPLAY_NAMES[label]
    status_text = "FRESH" if is_fresh else "NOT FRESH"

    # Dark overlay at bottom
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 140), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Border
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)

    # Main result
    cv2.putText(frame, f"{status_text}: {display_name}",
                (12, h - 105), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

    # Confidence bar
    bar_width = int((w - 30) * confidence)
    cv2.rectangle(frame, (12, h - 80), (w - 18, h - 62), (60, 60, 60), -1)
    cv2.rectangle(frame, (12, h - 80), (12 + bar_width, h - 62), color, -1)
    cv2.putText(frame, f"Confidence: {confidence:.1%}",
                (12, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Top 3 predictions
    sorted_idx = np.argsort(all_probs)[::-1][:3]
    for i, idx in enumerate(sorted_idx):
        name = DISPLAY_NAMES[CLASS_NAMES[idx]]
        prob = all_probs[idx]
        x = 12 + i * (w // 3)
        cv2.putText(frame, f"{name}: {prob:.0%}",
                    (x, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    return frame


# ============================================================
# Camera Mode
# ============================================================
def run_camera_mode(model, cap):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 50)
    print("CAMERA MODE - Controls:")
    print("  SPACE  = Capture & classify")
    print("  R      = Toggle real-time (continuous)")
    print("  S      = Save screenshot")
    print("  Q/ESC  = Quit")
    print("=" * 50 + "\n")

    realtime = False
    label, conf, probs = None, 0, None
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot read from camera")
            break

        display = frame.copy()

        # Real-time: classify every 8 frames
        if realtime:
            frame_count += 1
            if frame_count % 8 == 0:
                label, conf, probs = classify(model, frame)

        # Draw result
        if label is not None:
            display = draw_overlay(display, label, conf, probs)

        # Mode indicator
        if realtime:
            cv2.circle(display, (display.shape[1] - 20, 20), 8, (0, 0, 255), -1)
            cv2.putText(display, "LIVE", (display.shape[1] - 70, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        elif label is None:
            cv2.putText(display, "SPACE=Scan | R=Live | Q=Quit",
                        (8, display.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("FreshScan - Fruit Freshness Detector", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord(' '):
            label, conf, probs = classify(model, frame)
            print(f"  >> {DISPLAY_NAMES[label]} ({conf:.1%})")
        elif key == ord('r'):
            realtime = not realtime
            if not realtime:
                label, conf, probs = None, 0, None
            print(f"  >> Real-time: {'ON' if realtime else 'OFF'}")
        elif key == ord('s'):
            path = BASE_DIR / f"screenshot_{frame_count}.jpg"
            cv2.imwrite(str(path), display)
            print(f"  >> Saved: {path}")

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# Image File Mode (fallback if no camera)
# ============================================================
def run_image_mode(model):
    print("\n" + "=" * 50)
    print("IMAGE FILE MODE")
    print("=" * 50)

    # Check for test images
    test_dirs = [
        BASE_DIR / "test_images",
        BASE_DIR / "data" / "test",
    ]

    images = []
    for d in test_dirs:
        if d.exists():
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
                images.extend(d.rglob(ext))

    if not images:
        # Create test_images folder
        test_dir = BASE_DIR / "test_images"
        test_dir.mkdir(exist_ok=True)
        print(f"\nPut your fruit images in: {test_dir}")
        print("Then run this script again.")
        return

    print(f"\nFound {len(images)} images")
    print("Controls: LEFT/RIGHT arrow = navigate | Q = quit\n")

    idx = 0
    while True:
        img_path = images[idx]
        frame = cv2.imread(str(img_path))
        if frame is None:
            idx = (idx + 1) % len(images)
            continue

        label, conf, probs = classify(model, frame)

        # Resize for display
        display = cv2.resize(frame, (500, 400))
        display = draw_overlay(display, label, conf, probs)

        # Show filename
        cv2.putText(display, img_path.name, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(display, f"[{idx+1}/{len(images)}]", (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        cv2.imshow("FreshScan - Image Mode", display)

        key = cv2.waitKey(0) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == 83 or key == ord('d'):  # Right arrow or D
            idx = (idx + 1) % len(images)
        elif key == 81 or key == ord('a'):  # Left arrow or A
            idx = (idx - 1) % len(images)

    cv2.destroyAllWindows()


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("FreshScan - Fruit Freshness Detector")
    print("=" * 50)

    model = load_model()
    cap = find_camera()

    if cap is not None:
        run_camera_mode(model, cap)
    else:
        run_image_mode(model)

    print("\nDone!")
