import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


ROOT = Path(r"E:\Projects\dataset\5")
CHECKPOINT = Path("models/fight_cnn_lstm_trained.pth")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FightCNNLSTMNet(nn.Module):
    def __init__(self, sequence_length=16, feature_dim=64, hidden_dim=64):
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


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_frames(path):
    cap = cv2.VideoCapture(str(path))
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
    return frames


def predict_video(model, path):
    frames = load_frames(path)

    if len(frames) < SEQUENCE_LENGTH:
        raise RuntimeError("Video has fewer than 16 readable frames")

    max_start = len(frames) - SEQUENCE_LENGTH

    # Evaluate up to five temporal windows.
    starts = np.linspace(
        0, max_start,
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
    print("DEVICE:", DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model = FightCNNLSTMNet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    videos = []
    seen_hashes = set()

    for category, label in [
        ("NonViolence", 0),
        ("Violence", 1)
    ]:
        folder = ROOT / category

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".avi", ".mp4", ".mkv"}:
                continue

            digest = file_hash(path)

            if digest in seen_hashes:
                print("Skipping duplicate:", path.name)
                continue

            seen_hashes.add(digest)
            videos.append((path, label))

    print("\nUnique test videos:", len(videos))
    print("\nStarting independent test...\n")

    results = []

    for index, (path, actual) in enumerate(videos, 1):
        try:
            probability = predict_video(model, path)
            predicted = int(probability >= 0.5)

            results.append((actual, predicted, probability, path.name))

            actual_name = "VIOLENCE" if actual else "NON-VIOLENCE"
            predicted_name = (
                "VIOLENCE" if predicted else "NON-VIOLENCE"
            )

            status = "CORRECT" if actual == predicted else "WRONG"

            print(
                f"{index:02d}/{len(videos)} | {status} | "
                f"Actual: {actual_name} | "
                f"Predicted: {predicted_name} | "
                f"Probability: {probability:.3f} | "
                f"FILE: {path.name}"
            )

        except Exception as error:
            print("ERROR:", path.name, error)

    if not results:
        print("No videos were successfully tested.")
        return

    tn = fp = fn = tp = 0

    for actual, predicted, _, _ in results:
        if actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        else:
            tp += 1

    total = len(results)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    print("\n========== FINAL TEST RESULTS ==========")
    print("Videos tested:", total)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)
    print("----------------------------------------")
    print(f"Accuracy:  {accuracy:.3f} ({accuracy * 100:.1f}%)")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print("========================================")


if __name__ == "__main__":
    main()
