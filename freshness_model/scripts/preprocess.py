"""
Preprocess images and create train/val/test splits
Supports 6-class fruit freshness classification
"""
import os
import shutil
import random
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

# Configuration
IMG_SIZE = (224, 224)  # MobileNetV2 input size
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# Paths
BASE_DIR = Path(__file__).parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TRAIN_DIR = BASE_DIR / "data" / "train"
VAL_DIR = BASE_DIR / "data" / "val"
TEST_DIR = BASE_DIR / "data" / "test"

# 6 classes for multi-class classification
CATEGORIES = [
    'fresh_apple',
    'fresh_banana',
    'fresh_strawberry',
    'rotten_apple',
    'rotten_banana',
    'rotten_strawberry',
]


def clean_and_validate_images(source_dir):
    """Remove corrupted images and validate all images"""
    print("Validating and cleaning images...")

    valid_images = []
    removed_count = 0

    for category_dir in source_dir.iterdir():
        if not category_dir.is_dir():
            continue

        # Skip mixed categories (Quality Dataset)
        if "mixed" in category_dir.name:
            continue

        for img_path in category_dir.glob("*.*"):
            try:
                with Image.open(img_path) as img:
                    img.verify()

                with Image.open(img_path) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    if img.size[0] >= 32 and img.size[1] >= 32:
                        valid_images.append(img_path)
                    else:
                        removed_count += 1

            except Exception as e:
                print(f"  Removing corrupted: {img_path.name}")
                removed_count += 1
                try:
                    img_path.unlink()
                except:
                    pass

    print(f"  Valid images: {len(valid_images)}")
    print(f"  Removed: {removed_count}")

    return valid_images


def resize_image(img_path, output_path, size=IMG_SIZE):
    """Resize image while maintaining aspect ratio with padding"""
    with Image.open(img_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img.thumbnail(size, Image.Resampling.LANCZOS)

        new_img = Image.new('RGB', size, (0, 0, 0))

        paste_x = (size[0] - img.size[0]) // 2
        paste_y = (size[1] - img.size[1]) // 2
        new_img.paste(img, (paste_x, paste_y))

        new_img.save(output_path, 'JPEG', quality=95)


def create_splits():
    """Create train/val/test splits for 6 categories"""
    print("\n" + "=" * 50)
    print("Creating Train/Val/Test Splits (6 classes)")
    print("=" * 50)

    # Clean output directories
    for dir_path in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if dir_path.exists():
            shutil.rmtree(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    for category in CATEGORIES:
        source_cat_dir = PROCESSED_DIR / category

        if not source_cat_dir.exists():
            print(f"  Warning: {category} not found")
            continue

        images = list(source_cat_dir.glob("*.*"))

        if len(images) == 0:
            print(f"  Warning: No images in {category}")
            continue

        random.shuffle(images)

        # Split
        train_imgs, temp_imgs = train_test_split(
            images, test_size=(VAL_SPLIT + TEST_SPLIT), random_state=RANDOM_SEED
        )
        val_imgs, test_imgs = train_test_split(
            temp_imgs, test_size=TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT), random_state=RANDOM_SEED
        )

        print(f"\n{category}:")
        print(f"  Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

        # Copy and resize images into split directories
        splits = [
            (train_imgs, TRAIN_DIR),
            (val_imgs, VAL_DIR),
            (test_imgs, TEST_DIR)
        ]

        for img_list, target_base_dir in splits:
            target_dir = target_base_dir / category
            target_dir.mkdir(parents=True, exist_ok=True)

            for i, img_path in enumerate(img_list):
                output_path = target_dir / f"{category}_{i:04d}.jpg"
                resize_image(img_path, output_path)


def print_final_summary():
    """Print final data distribution"""
    print("\n" + "=" * 50)
    print("Final Data Distribution")
    print("=" * 50)

    for split_name, split_dir in [("Train", TRAIN_DIR), ("Val", VAL_DIR), ("Test", TEST_DIR)]:
        print(f"\n{split_name}:")

        if not split_dir.exists():
            print("  Not created yet")
            continue

        total = 0
        for category_dir in sorted(split_dir.iterdir()):
            if category_dir.is_dir():
                count = len(list(category_dir.glob("*.jpg")))
                print(f"  {category_dir.name}: {count}")
                total += count

        print(f"  Total: {total}")


def create_class_labels():
    """Create class labels JSON for web inference"""
    import json

    labels = {
        "classes": CATEGORIES,
        "num_classes": len(CATEGORIES),
        "display_names": {
            "fresh_apple": "Fresh Apple",
            "fresh_banana": "Fresh Banana",
            "fresh_strawberry": "Fresh Strawberry",
            "rotten_apple": "Rotten Apple",
            "rotten_banana": "Rotten Banana",
            "rotten_strawberry": "Rotten Strawberry",
        },
        "freshness": {
            "fresh_apple": "fresh",
            "fresh_banana": "fresh",
            "fresh_strawberry": "fresh",
            "rotten_apple": "rotten",
            "rotten_banana": "rotten",
            "rotten_strawberry": "rotten",
        },
        "recommendations": {
            "fresh_apple": "This apple looks fresh and safe to consume.",
            "fresh_banana": "This banana looks fresh and safe to consume.",
            "fresh_strawberry": "This strawberry looks fresh and safe to consume.",
            "rotten_apple": "This apple shows signs of decay. Not recommended for consumption.",
            "rotten_banana": "This banana shows signs of decay. Not recommended for consumption.",
            "rotten_strawberry": "This strawberry shows signs of decay. Not recommended for consumption.",
        }
    }

    labels_path = BASE_DIR / "web_export" / "labels.json"
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    with open(labels_path, 'w') as f:
        json.dump(labels, f, indent=2)

    print(f"\nClass labels saved to: {labels_path}")


if __name__ == "__main__":
    # Validate images
    clean_and_validate_images(PROCESSED_DIR)

    # Create splits
    create_splits()

    # Print summary
    print_final_summary()

    # Create labels for web
    create_class_labels()

    print("\nPreprocessing complete!")
