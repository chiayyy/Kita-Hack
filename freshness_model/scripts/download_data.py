"""
Organize locally downloaded fruit freshness datasets
No Kaggle API needed - works with manually downloaded data
"""
import os
import shutil
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Dataset paths (locally downloaded)
DATASET_DIR = BASE_DIR.parent / "Dataset"
FRUIT_FRESHNESS_DIR = DATASET_DIR / "archive (1)" / "Fruit Freshness Dataset" / "Fruit Freshness Dataset"
QUALITY_DIR = DATASET_DIR / "archive" / "Quality Dataset"


def organize_fruit_freshness():
    """Organize Fruit Freshness Dataset into 6 categories"""
    print("=" * 50)
    print("Organizing Fruit Freshness Dataset")
    print("=" * 50)

    # Mapping: (fruit, state) -> category name
    mapping = {
        ("Apple", "Fresh"): "fresh_apple",
        ("Apple", "Rotten"): "rotten_apple",
        ("Banana", "Fresh"): "fresh_banana",
        ("Banana", "Rotten"): "rotten_banana",
        ("Strawberry", "Fresh"): "fresh_strawberry",
        ("Strawberry", "Rotten"): "rotten_strawberry",
    }

    total_copied = 0

    for (fruit, state), category in mapping.items():
        source_dir = FRUIT_FRESHNESS_DIR / fruit / state

        if not source_dir.exists():
            print(f"  Warning: {source_dir} not found, skipping")
            continue

        target_dir = PROCESSED_DIR / category
        target_dir.mkdir(parents=True, exist_ok=True)

        images = [f for f in source_dir.iterdir()
                  if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.webp')]

        count = 0
        for i, img_path in enumerate(images):
            ext = img_path.suffix
            dst = target_dir / f"{category}_{i:04d}{ext}"
            try:
                shutil.copy2(img_path, dst)
                count += 1
            except Exception as e:
                print(f"  Error copying {img_path.name}: {e}")

        print(f"  {category}: {count} images")
        total_copied += count

    return total_copied


def organize_quality_dataset():
    """
    Copy Quality Dataset (generic fresh/rotten) into processed folder.
    These are mixed fruit types without specific fruit labels,
    stored separately for potential future use.
    """
    print("\n" + "=" * 50)
    print("Organizing Quality Dataset (generic fresh/rotten)")
    print("=" * 50)

    total_copied = 0

    for split in ["train", "test", "valid"]:
        for state in ["fresh", "rotten"]:
            source_dir = QUALITY_DIR / split / state

            if not source_dir.exists():
                continue

            # Store as fresh_mixed / rotten_mixed for reference
            category = f"{state}_mixed"
            target_dir = PROCESSED_DIR / category
            target_dir.mkdir(parents=True, exist_ok=True)

            # Get existing file count to avoid overwriting
            existing = len(list(target_dir.glob("*.*")))

            images = [f for f in source_dir.iterdir()
                      if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.webp')]

            count = 0
            for i, img_path in enumerate(images):
                ext = img_path.suffix
                dst = target_dir / f"{category}_{existing + i:04d}{ext}"
                try:
                    shutil.copy2(img_path, dst)
                    count += 1
                except Exception as e:
                    print(f"  Error copying {img_path.name}: {e}")

            total_copied += count

        print(f"  {split}: copied {count} images")

    return total_copied


def print_summary():
    """Print summary of organized data"""
    print("\n" + "=" * 50)
    print("Data Summary")
    print("=" * 50)

    total = 0
    for category_dir in sorted(PROCESSED_DIR.iterdir()):
        if category_dir.is_dir():
            count = len(list(category_dir.glob("*.*")))
            marker = " (not used in 6-class training)" if "mixed" in category_dir.name else ""
            print(f"  {category_dir.name}: {count} images{marker}")
            total += count

    print(f"\n  Total: {total} images")
    print("\nData ready for preprocessing!")


if __name__ == "__main__":
    # Clean processed directory
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Check dataset paths
    if not FRUIT_FRESHNESS_DIR.exists():
        print(f"Error: Fruit Freshness Dataset not found at: {FRUIT_FRESHNESS_DIR}")
        print("Please place your dataset in the Dataset folder.")
        exit(1)

    # Organize main dataset (6 classes)
    fruit_count = organize_fruit_freshness()

    # Organize quality dataset (stored as mixed, for reference)
    if QUALITY_DIR.exists():
        quality_count = organize_quality_dataset()
    else:
        print(f"\nNote: Quality Dataset not found at {QUALITY_DIR}, skipping")

    # Print summary
    print_summary()
