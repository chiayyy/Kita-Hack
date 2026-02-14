"""
Main pipeline script to run all steps for fruit freshness model
"""
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
SCRIPTS_DIR = BASE_DIR / "scripts"


def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print("\n" + "=" * 60)
    print(f"STEP: {description}")
    print("=" * 60 + "\n")

    script_path = SCRIPTS_DIR / script_name

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR)
    )

    if result.returncode != 0:
        print(f"\nError running {script_name}")
        return False

    return True


def main():
    print("=" * 60)
    print("FRUIT FRESHNESS MODEL - TRAINING PIPELINE (6 classes)")
    print("=" * 60)

    steps = [
        ("download_data.py", "Organizing local datasets (no Kaggle needed)"),
        ("preprocess.py", "Preprocessing and splitting data (6 classes)"),
        ("train.py", "Training the model (MobileNetV2 fine-tuning)"),
        ("convert_to_tfjs.py", "Converting to TensorFlow.js for web"),
    ]

    for script, description in steps:
        success = run_script(script, description)
        if not success:
            print(f"\nPipeline stopped at: {description}")
            print("Please fix the error and run again.")
            return False

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("""
Your model is ready for web integration!

Files are in: freshness_model/web_export/
  - tfjs_model/     : TensorFlow.js model files
  - freshness_classifier.js : JavaScript helper class
  - model_metadata.json     : Model configuration
  - index.html              : Test page

To test locally:
  1. cd freshness_model/web_export
  2. python -m http.server 8000
  3. Open http://localhost:8000 in your browser
""")

    return True


if __name__ == "__main__":
    main()
