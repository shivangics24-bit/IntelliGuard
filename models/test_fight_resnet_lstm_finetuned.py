import hashlib
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from fight_resnet_lstm import FightResNetLSTM


ROOT = Path(__file__).resolve().parent.parent
TEST_ROOT = Path(r"E:\Projects\dataset\5")
CHECKPOINT = ROOT / "models" / "fight_resnet_lstm_finetuned.pth"
OUTPUT_CSV = ROOT / "models" / "resnet_lstm_finetuned_test_results.csv"

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
WINDOWS = 5
THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def preprocess(frames):
    tensor = torch.from_numpy(
        np.asarray(frames).copy()
    ).permute(0, 3, 1, 2).float() / 255.0

    return (tensor - MEAN) / STD


def read_windows(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError(f"Invalid frame count: {path}")

    max_start = max(0, total - SEQUENCE_LENGTH)

    starts = np.linspace(
        0,
        max_start,
        num=min(WINDOWS, max_start + 1),
        dtype=int
    )

    targets = {
        int(start) + offset
        for start in starts
        for offset in range(SEQUENCE_LENGTH)
    }

    selected = {}
    frame_index = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index in targets:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA
            )
            selected[frame_index] = frame

        frame_index += 1

        if frame_index > max(targets):
            break

    cap.release()

    windows = []

    for start in starts:
        frames = []

        for offset in range(SEQUENCE_LENGTH):
            frame_no = int(start) + offset

            if frame_no in selected:
                frames.append(selected[frame_no])
            elif frames:
                frames.append(frames[-1].copy())

        if not frames:
            raise RuntimeError(f"No frames decoded: {path}")

        while len(frames) < SEQUENCE_LENGTH:
            frames.append(frames[-1].copy())

        windows.append(preprocess(frames))

    return windows


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if not TEST_ROOT.exists():
        raise FileNotFoundError(TEST_ROOT)

    print("Device:", DEVICE)
    if USE_AMP:
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = FightResNetLSTM().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint validation loss:", checkpoint["best_val_loss"])

    items = []
    seen_hashes = set()
    duplicate_count = 0

    extensions = {".mp4", ".avi", ".mkv", ".mov"}

    for folder_name, label in [
        ("NonViolence", 0),
        ("Violence", 1)
    ]:
        folder = TEST_ROOT / folder_name

        if not folder.exists():
            raise FileNotFoundError(folder)

        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue

            digest = sha256_file(path)

            if digest in seen_hashes:
                duplicate_count += 1
                print("Skipping exact duplicate:", path.name)
                continue

            seen_hashes.add(digest)
            items.append((path, label))

    print("\nUnique test videos:", len(items))
    print("Exact duplicate copies skipped:", duplicate_count)
    print("Threshold:", THRESHOLD)
    print("Windows per video:", WINDOWS)

    tp = fp = tn = fn = 0
    errors = 0
    results = []

    for index, (path, actual) in enumerate(items, start=1):
        try:
            windows = read_windows(path)
            probabilities = []

            with torch.no_grad():
                for window in windows:
                    video = window.unsqueeze(0).to(DEVICE)

                    with torch.amp.autocast(
                        device_type=DEVICE.type,
                        enabled=USE_AMP
                    ):
                        logits = model(video)
                        probs = torch.softmax(logits, dim=1)

                    probabilities.append(probs[0])

            mean_probs = torch.stack(probabilities).mean(dim=0)
            probability = mean_probs[1].item()
            predicted = int(probability >= THRESHOLD)

            if actual == 0 and predicted == 0:
                tn += 1
            elif actual == 0 and predicted == 1:
                fp += 1
            elif actual == 1 and predicted == 0:
                fn += 1
            else:
                tp += 1

            results.append({
                "file": path.name,
                "actual": actual,
                "predicted": predicted,
                "violence_probability": round(probability, 6),
                "correct": actual == predicted
            })

        except Exception as exc:
            errors += 1
            print("ERROR:", path.name, "|", exc)

        if index % 10 == 0 or index == len(items):
            print(f"Processed {index}/{len(items)}")

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file",
                "actual",
                "predicted",
                "violence_probability",
                "correct"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL INDEPENDENT TEST ==========")
    print("Videos evaluated:", total)
    print("Errors:", errors)
    print("TN:", tn, "| FP:", fp)
    print("FN:", fn, "| TP:", tp)
    print("Accuracy:", f"{accuracy:.3f}")
    print("Precision:", f"{precision:.3f}")
    print("Recall:", f"{recall:.3f}")
    print("F1 Score:", f"{f1:.3f}")
    print("Results CSV:", OUTPUT_CSV)
    print("============================================")


if __name__ == "__main__":
    main()
