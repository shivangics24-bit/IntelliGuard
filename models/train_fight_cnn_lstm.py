import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------- CONFIGURATION ----------------

MANIFEST = Path("models/fight_dataset_manifest.csv")
SAVE_PATH = Path("models/fight_cnn_lstm_trained.pth")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
BATCH_SIZE = 2
EPOCHS = 8
LEARNING_RATE = 0.0003
PATIENCE = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ---------------- MODEL ----------------

class FightCNNLSTMNet(nn.Module):
    def __init__(self, sequence_length=16, feature_dim=64, hidden_dim=64):
        super().__init__()

        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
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
        batch, seq, channels, height, width = x.shape

        x = x.reshape(batch * seq, channels, height, width)
        features = self.spatial_cnn(x)
        features = features.reshape(batch, seq, -1)

        lstm_out, _ = self.lstm(features)
        return self.classifier(lstm_out[:, -1, :])


# ---------------- DATASET ----------------

class FightVideoDataset(Dataset):
    def __init__(self, split, training=False):
        self.items = []
        self.training = training

        with MANIFEST.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                if row["split"] == split:
                    self.items.append(
                        (Path(row["path"]), int(row["label"]))
                    )

        if not self.items:
            raise RuntimeError(f"No videos found for split: {split}")

        labels = [label for _, label in self.items]

        print(
            f"{split.upper()}: {len(self.items)} videos | "
            f"NonViolence={labels.count(0)} | "
            f"Violence={labels.count(1)}"
        )

    
    def load_frames(self, path):
        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total <= 0:
            cap.release()
            raise RuntimeError(f"Invalid frame count: {path}")

        if total >= SEQUENCE_LENGTH:
            if self.training:
                start = random.randint(0, total - SEQUENCE_LENGTH)
            else:
                start = (total - SEQUENCE_LENGTH) // 2
        else:
            start = 0

        frames = []
        frame_index = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_index >= start:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(
                    frame,
                    (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_AREA
                )

                frames.append(frame)

                if len(frames) >= SEQUENCE_LENGTH:
                    break

            frame_index += 1

        cap.release()

        if not frames:
            raise RuntimeError(f"No frames decoded: {path}")

        while len(frames) < SEQUENCE_LENGTH:
            frames.append(frames[-1].copy())

        return np.asarray(frames, dtype=np.uint8)


    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]

        try:
            frames = self.load_frames(path)
        except Exception as exc:
            raise RuntimeError(
                f"Dataset loading failed for {path}: {exc}"
            ) from exc

        if self.training and random.random() < 0.5:
            frames = frames[:, :, ::-1, :].copy()

        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2)
        tensor = tensor.float() / 255.0

        return tensor, torch.tensor(label, dtype=torch.long)


# ---------------- EVALUATION ----------------

def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    tp = fp = fn = 0

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):
                logits = model(videos)
                loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            tp += ((predictions == 1) & (labels == 1)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()

    accuracy = correct / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return (
        total_loss / max(total, 1),
        accuracy,
        precision,
        recall
    )


# ---------------- TRAINING ----------------

def main():
    print("Device:", DEVICE)
    print("Mixed precision:", USE_AMP)
    print("GPU:", torch.cuda.get_device_name(0) if USE_AMP else "CPU")

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST}")

    train_data = FightVideoDataset("train", training=True)
    val_data = FightVideoDataset("val", training=False)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=USE_AMP
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=USE_AMP
    )

    model = FightCNNLSTMNet(
        sequence_length=SEQUENCE_LENGTH
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting training...\n")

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
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(train_loader)}"
                )

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)

        val_loss, val_accuracy, precision, recall = evaluate(
            model, val_loader, criterion
        )

        scheduler.step(val_loss)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.3f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f}\n"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "sequence_length": SEQUENCE_LENGTH,
                "image_size": IMAGE_SIZE,
                "class_names": ["non_violence", "violence"],
                "best_val_loss": best_val_loss,
                "epoch": epoch + 1
            }, SAVE_PATH)

            print("Saved best checkpoint:", SAVE_PATH)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nTRAINING COMPLETE")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Checkpoint:", SAVE_PATH)


if __name__ == "__main__":
    main()
