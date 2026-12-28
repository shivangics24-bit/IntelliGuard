import random
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------- CONFIGURATION ----------------

ROOT = Path(r"E:\Projects\dataset")
SAVE_PATH = Path("models/fight_cnn_lstm_trained.pth")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
BATCH_SIZE = 2
EPOCHS = 15
LEARNING_RATE = 0.0003
PATIENCE = 4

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

        # Raw logits: CrossEntropyLoss applies log-softmax internally.
        # Parameter shapes remain compatible with the existing detector.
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


# ---------------- VIDEO DATASET ----------------

class FightVideoDataset(Dataset):
    def __init__(self, folder_numbers, training=False):
        self.items = []
        self.training = training
        self.cache = {}

        # Exact file hashes prevent the duplicate from entering the dataset.
        seen_hashes = set()

        for folder_num in folder_numbers:
            for category, label in [
                ("NonViolence", 0),
                ("Violence", 1)
            ]:
                folder = ROOT / str(folder_num) / category

                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() not in {".avi", ".mp4", ".mkv"}:
                        continue

                    digest = hashlib.sha256(path.read_bytes()).hexdigest()

                    if digest in seen_hashes:
                        print("Skipping duplicate:", path.name)
                        continue

                    seen_hashes.add(digest)
                    self.items.append((path, label))

        print(
            f"Folders {folder_numbers}: "
            f"{len(self.items)} unique videos"
        )

    def __len__(self):
        return len(self.items)

    def load_video(self, path):
        if path in self.cache:
            return self.cache[path]

        cap = cv2.VideoCapture(str(path))
        frames = []

        while True:
            success, frame = cap.read()
            if not success:
                break

            # Resize and convert BGR to RGB.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA
            )
            frames.append(frame)

        cap.release()

        if not frames:
            raise RuntimeError(f"Cannot decode video: {path}")

        frames = np.asarray(frames, dtype=np.uint8)
        self.cache[path] = frames

        return frames

    def __getitem__(self, index):
        path, label = self.items[index]
        frames = self.load_video(path)

        total = len(frames)

               # Sample 16 consecutive frames to match live inference.
        if total >= SEQUENCE_LENGTH:
            if self.training:
                start = random.randint(
                    0, total - SEQUENCE_LENGTH
                )
            else:
                start = (total - SEQUENCE_LENGTH) // 2

            selected = frames[
                start:start + SEQUENCE_LENGTH
            ].copy()
        else:
            selected = np.repeat(
                frames[-1:],
                SEQUENCE_LENGTH,
                axis=0
            )

        # Apply the same horizontal flip to every frame in a sequence.
        if self.training and random.random() < 0.5:
            selected = selected[:, :, ::-1, :].copy()

        # Convert to float tensor in [0, 1], RGB channel order.
        tensor = torch.from_numpy(selected).permute(0, 3, 1, 2)
        tensor = tensor.float() / 255.0

        return tensor, torch.tensor(label, dtype=torch.long)


# ---------------- TRAINING ----------------

def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    true_positive = 0
    false_positive = 0
    false_negative = 0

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

            true_positive += (
                (predictions == 1) & (labels == 1)
            ).sum().item()

            false_positive += (
                (predictions == 1) & (labels == 0)
            ).sum().item()

            false_negative += (
                (predictions == 0) & (labels == 1)
            ).sum().item()

    accuracy = correct / max(total, 1)
    precision = true_positive / max(
        true_positive + false_positive, 1
    )
    recall = true_positive / max(
        true_positive + false_negative, 1
    )

    return (
        total_loss / max(total, 1),
        accuracy,
        precision,
        recall
    )


def main():
    print("Device:", DEVICE)
    print("Mixed precision:", USE_AMP)
    print("GPU:", torch.cuda.get_device_name(0) if USE_AMP else "CPU")

    # Split by folder to avoid video-level leakage.
    train_data = FightVideoDataset([1, 2, 3], training=True)
    val_data = FightVideoDataset([4], training=False)

    # Folder 5 is deliberately NOT loaded during training.
    # It will be used for final independent evaluation later.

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

        for videos, labels in train_loader:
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
                model.parameters(), max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)

        val_loss, val_accuracy, precision, recall = evaluate(
            model, val_loader, criterion
        )

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.3f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f}"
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

            print("  Saved best checkpoint:", SAVE_PATH)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nTRAINING COMPLETE")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Checkpoint:", SAVE_PATH)


if __name__ == "__main__":
    main()
