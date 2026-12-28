from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import csv
import random

ROOT = Path(r"E:\Projects\dataset")
KAGGLE = ROOT / "real life violence situations" / "Real Life Violence Dataset"

OUTPUT = Path("models/fight_dataset_manifest.csv")
SEED = 42
EXTENSIONS = {".mp4", ".avi", ".mkv"}

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def collect(folder, label, source):
    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    result = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            result.append({
                "path": str(path.resolve()),
                "label": label,
                "class_name": "Violence" if label == 1 else "NonViolence",
                "source": source,
                "sha256": file_hash(path)
            })
    return result

print("Checking Kaggle dataset...")

kaggle_items = []
kaggle_items += collect(KAGGLE / "NonViolence", 0, "Kaggle")
kaggle_items += collect(KAGGLE / "Violence", 1, "Kaggle")

# Group exact duplicates by SHA-256.
groups = defaultdict(list)
for item in kaggle_items:
    groups[item["sha256"]].append(item)

clean_kaggle = []
duplicate_groups = 0
removed_duplicates = 0

for digest, items in groups.items():
    if len(items) == 1:
        clean_kaggle.append(items[0])
        continue

    duplicate_groups += 1
    labels = {item["label"] for item in items}

    if len(labels) > 1:
        names = {Path(item["path"]).name for item in items}

        # Confirm the known tennis label conflict only.
        if names != {"V_504.mp4", "NV_226.mp4"}:
            raise RuntimeError(
                f"Unexpected cross-label duplicate: {names}. "
                "Review it before continuing."
            )

        keep = next(item for item in items if item["label"] == 0)
        clean_kaggle.append(keep)
        removed_duplicates += len(items) - 1
        print("Corrected known tennis conflict:", names)
    else:
        # Keep one copy of same-label duplicates.
        items.sort(key=lambda x: x["path"])
        clean_kaggle.append(items[0])
        removed_duplicates += len(items) - 1

# Split Kaggle videos separately for each class.
random.seed(SEED)
kaggle_train = []
kaggle_val = []

for label in [0, 1]:
    class_items = [x for x in clean_kaggle if x["label"] == label]
    random.shuffle(class_items)

    val_count = max(1, round(len(class_items) * 0.10))
    kaggle_val.extend(class_items[:val_count])
    kaggle_train.extend(class_items[val_count:])

# Original folders 1-3 are training.
original_train = []
for folder_num in [1, 2, 3]:
    for category, label in [("NonViolence", 0), ("Violence", 1)]:
        original_train += collect(
            ROOT / str(folder_num) / category,
            label,
            f"Original folder {folder_num}"
        )

# Original folder 4 is validation.
original_val = []
for category, label in [("NonViolence", 0), ("Violence", 1)]:
    original_val += collect(
        ROOT / "4" / category,
        label,
        "Original folder 4"
    )

train_items = original_train + kaggle_train
val_items = original_val + kaggle_val

# Ensure no exact video appears in both splits.
train_hashes = {x["sha256"] for x in train_items}
val_hashes = {x["sha256"] for x in val_items}
overlap = train_hashes.intersection(val_hashes)

if overlap:
    raise RuntimeError(
        f"Exact duplicate leakage between training and validation: {len(overlap)}"
    )

# Write manifest.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split", "label", "class_name",
            "source", "path", "sha256"
        ]
    )
    writer.writeheader()

    for item in train_items:
        writer.writerow({"split": "train", **item})

    for item in val_items:
        writer.writerow({"split": "val", **item})

def show_counts(name, items):
    counts = Counter(x["label"] for x in items)
    print(
        f"{name}: Total={len(items)}, "
        f"NonViolence={counts[0]}, Violence={counts[1]}"
    )

print("\n========== DATASET SUMMARY ==========")
print("Kaggle original videos:", len(kaggle_items))
print("Kaggle duplicate groups:", duplicate_groups)
print("Kaggle removed duplicate copies:", removed_duplicates)
show_counts("Kaggle cleaned", clean_kaggle)
show_counts("Training", train_items)
show_counts("Validation", val_items)
print("Exact train/validation overlap:", len(overlap))
print("Manifest:", OUTPUT.resolve())
print("Original folder 5: NOT USED")
print("Original videos: NOT DELETED")
print("=====================================")
