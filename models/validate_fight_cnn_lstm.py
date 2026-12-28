import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "fight_dataset_manifest.csv"
CHECKPOINT = ROOT / "models" / "fight_cnn_lstm_trained.pth"
OUTPUT = ROOT / "models" / "validation_predictions.csv"

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FightCNNLSTMNet(nn.Module):
    def __init__(self, feature_dim=64, hidden_dim=64):
        super().__init__()

        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, feature_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        b, s, c, h, w = x.shape
        x = x.reshape(b * s, c, h, w)
        features = self.spatial_cnn(x)
        features = features.reshape(b, s, -1)
        lstm_out, _ = self.lstm(features)
        return self.classifier(lstm_out[:, -1, :])


def predict_video(model, path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    frames = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )
        frames.append(frame)

    cap.release()

    if len(frames) < SEQUENCE_LENGTH:
        raise RuntimeError(f"Only {len(frames)} readable frames")

    max_start = len(frames) - SEQUENCE_LENGTH

    starts = np.linspace(
        0,
        max_start,
        num=min(5, max_start + 1),
        dtype=int
    )

    probabilities = []

    model.eval()

    with torch.no_grad():
        for start in starts:
            selected = np.asarray(
                frames[start:start + SEQUENCE_LENGTH]
            ).copy()

            tensor = torch.from_numpy(selected)
            tensor = tensor.permute(0, 3, 1, 2)
            tensor = tensor.float().div(255.0)
            tensor = tensor.unsqueeze(0).to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)

            probabilities.append(probs[0, 1].item())

    return float(np.mean(probabilities))


def main():
    print("Device:", DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model = FightCNNLSTMNet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint validation loss:", checkpoint["best_val_loss"])

    videos = []

    with open(MANIFEST, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == "val":
                videos.append((
                    Path(row["path"]),
                    int(row["label"])
                ))

    print("Validation videos:", len(videos))
    print("\nStarting validation...\n")

    results = []
    errors = []

    for index, (path, actual) in enumerate(videos, 1):
        try:
            probability = predict_video(model, path)
            predicted = int(probability >= 0.5)

            results.append({
                "file": path.name,
                "path": str(path),
                "actual": actual,
                "predicted": predicted,
                "violence_probability": round(probability, 6)
            })

            print(
                f"{index}/{len(videos)} | "
                f"{'CORRECT' if actual == predicted else 'WRONG'} | "
                f"Actual: {actual} | Predicted: {predicted} | "
                f"Probability: {probability:.3f} | {path.name}"
            )

        except Exception as error:
            errors.append((str(path), str(error)))
            print("ERROR:", path.name, error)

    tn = fp = fn = tp = 0

    for result in results:
        actual = result["actual"]
        predicted = result["predicted"]

        if actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        else:
            tp += 1

    total = len(results)

    if total == 0:
        print("No videos were successfully evaluated.")
        return

    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file", "path", "actual",
                "predicted", "violence_probability"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== VALIDATION RESULTS ==========")
    print("Videos evaluated:", total)
    print("Videos with errors:", len(errors))
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)
    print("----------------------------------------")
    print(f"Accuracy:  {accuracy:.3f} ({accuracy * 100:.1f}%)")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print("Predictions saved:", OUTPUT)
    print("========================================")


if __name__ == "__main__":
    main()
