
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from fight_resnet_lstm import FightResNetLSTM


ROOT = Path(__file__).resolve().parent.parent

MANIFEST = ROOT / "models" / "fight_dataset_manifest.csv"

# Existing checkpoint: only used as the starting point.
OLD_CHECKPOINT = ROOT / "models" / "fight_resnet_lstm_experimental.pth"

# New checkpoint: does NOT overwrite the old one.
SAVE_PATH = ROOT / "models" / "fight_resnet_lstm_finetuned.pth"

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
BATCH_SIZE = 1

EPOCHS = 8
PATIENCE = 3
VAL_WINDOWS = 3

# Different learning rates for ResNet and LSTM.
RESNET_LR = 0.00001
HEAD_LR = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


def preprocess(frames):
    tensor = torch.from_numpy(
        np.asarray(frames).copy()
    ).permute(0, 3, 1, 2).float() / 255.0

    return (tensor - MEAN) / STD


def read_training_sequence(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError(f"Invalid frame count: {path}")

    # Choose a different random temporal section when sampled again.
    max_start = max(0, total - SEQUENCE_LENGTH)

    start = random.randint(0, max_start)

    frames = []
    index = 0

    while len(frames) < SEQUENCE_LENGTH:
        success, frame = cap.read()

        if not success:
            break

        if index >= start:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA
            )

            frames.append(frame)

        index += 1

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded: {path}")

    while len(frames) < SEQUENCE_LENGTH:
        frames.append(frames[-1].copy())

    return np.asarray(frames, dtype=np.uint8)


def read_validation_windows(path):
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
        num=min(VAL_WINDOWS, max_start + 1),
        dtype=int
    )

    targets = {
        start + offset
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
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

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
            frame_no = start + offset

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


class FightDataset(Dataset):

    def __init__(self):
        self.items = []

        with MANIFEST.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                if row["split"] == "train":
                    self.items.append((
                        Path(row["path"]),
                        int(row["label"])
                    ))

        labels = [label for _, label in self.items]

        print(
            "TRAIN:", len(self.items),
            "| NonViolence:", labels.count(0),
            "| Violence:", labels.count(1)
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]

        try:
            frames = read_training_sequence(path)

            # Horizontal flip augmentation.
            if random.random() < 0.5:
                frames = frames[:, :, ::-1, :].copy()

            return (
                preprocess(frames),
                torch.tensor(label, dtype=torch.long)
            )

        except Exception as exc:
            raise RuntimeError(
                f"Failed loading {path}: {exc}"
            ) from exc


def evaluate(model, validation_items):

    model.eval()

    tp = fp = tn = fn = 0
    total_loss = 0.0

    with torch.no_grad():

        for path, actual in validation_items:

            windows = read_validation_windows(path)
            probabilities = []

            for window in windows:

                video = window.unsqueeze(0).to(DEVICE)

                with torch.amp.autocast(
                    device_type=DEVICE.type,
                    enabled=USE_AMP
                ):
                    logits = model(video)
                    probs = torch.softmax(logits, dim=1)

                probabilities.append(probs[0])

            mean_probs = torch.stack(
                probabilities
            ).mean(dim=0)

            probability = mean_probs[1].item()
            predicted = int(probability >= 0.5)

            total_loss -= np.log(
                max(mean_probs[actual].item(), 1e-8)
            )

            if actual == 0 and predicted == 0:
                tn += 1
            elif actual == 0 and predicted == 1:
                fp += 1
            elif actual == 1 and predicted == 0:
                fn += 1
            else:
                tp += 1

    total = len(validation_items)

    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return (
        total_loss / max(total, 1),
        accuracy,
        precision,
        recall,
        f1
    )


def main():

    print("Device:", DEVICE)

    if USE_AMP:
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2
            ),
            "GB"
        )

    print("Mixed precision:", USE_AMP)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    if not OLD_CHECKPOINT.exists():
        raise FileNotFoundError(OLD_CHECKPOINT)

    train_data = FightDataset()

    validation_items = []

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            if row["split"] == "val":
                validation_items.append((
                    Path(row["path"]),
                    int(row["label"])
                ))

    print("VALIDATION:", len(validation_items))
    print("Validation windows:", VAL_WINDOWS)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=USE_AMP
    )

    model = FightResNetLSTM().to(DEVICE)

    # Load the previous epoch-5 trained weights.
    print("\nLoading existing checkpoint...")

    checkpoint = torch.load(
        OLD_CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print("Previous checkpoint epoch:", checkpoint["epoch"])
    print("Previous validation loss:", checkpoint["best_val_loss"])

    model = model.to(DEVICE)

    # ResNet layer4 parameters.
    resnet_parameters = list(model.cnn[7].parameters())

    # LSTM and classifier parameters.
    head_parameters = (
        list(model.lstm.parameters())
        + list(model.classifier.parameters())
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": resnet_parameters,
                "lr": RESNET_LR
            },
            {
                "params": head_parameters,
                "lr": HEAD_LR
            }
        ],
        weight_decay=0.01
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_val_loss = float("inf")
    patience_count = 0

    SAVE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nStarting fine-tuning...")
    print("ResNet layer4 LR:", RESNET_LR)
    print("LSTM/classifier LR:", HEAD_LR)
    print("New checkpoint:", SAVE_PATH)
    print()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for batch_index, (videos, labels) in enumerate(train_loader):

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):
                logits = model(videos)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                [
                    p for p in model.parameters()
                    if p.requires_grad
                ],
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

            if (batch_index + 1) % 100 == 0:

                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(train_loader)}"
                )

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)

        (
            val_loss,
            val_accuracy,
            precision,
            recall,
            f1
        ) = evaluate(model, validation_items)

        scheduler.step(val_loss)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}\n"
            f"Train Loss: {train_loss:.4f}\n"
            f"Train Accuracy: {train_accuracy:.3f}\n"
            f"Val Loss: {val_loss:.4f}\n"
            f"Val Accuracy: {val_accuracy:.3f}\n"
            f"Precision: {precision:.3f}\n"
            f"Recall: {recall:.3f}\n"
            f"F1: {f1:.3f}\n"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_count = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss,
                    "sequence_length": SEQUENCE_LENGTH,
                    "image_size": IMAGE_SIZE,
                    "class_names": [
                        "non_violence",
                        "violence"
                    ],
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                },
                SAVE_PATH
            )

            print("Saved best fine-tuned checkpoint.")

        else:

            patience_count += 1

        if patience_count >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nFINE-TUNING COMPLETE")
    print("Best validation loss:", round(best_val_loss, 4))
    print("New checkpoint:", SAVE_PATH)


if __name__ == "__main__":
    main()
