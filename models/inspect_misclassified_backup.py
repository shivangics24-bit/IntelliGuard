import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(r"E:\Projects\dataset\5")
CHECKPOINT = Path("models/fight_cnn_lstm_trained.pth")
OUTPUT = Path("models/misclassified_frames")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MISCLASSIFIED = {
    "football_crowds__2008_Penn_State_Football_Crowd_Pump_Up_Video__rmcmillen50__rQB1R.avi",
    "football_crowds_cheering__Sandy_Creek_High_School_Football__cartmanspeedzone__jpX-DHradPo.avi",
    "football_crowds_cheering__The_Crowd__Rosiercentral__aqIzMGff5ak.avi",
    "stadium_crowds__2008_Penn_State_Football_Crowd_Pump_Up_Video__rmcmillen50__rQB1R.avi",
    "stadium_crowds__Tokyo_Yakult_Swallows_Home_Run_Celebration__wackycamper32__cX9ln.avi",
    "fans_violence__Hardcore_Supporter_Fight_Extreme_Violence_Final_Four_Volley_Praha__javierulf__jzmiAbjN6Mw.avi",
    "football_violence__English_Hooligans__JohnLaw__Wob3r1Leamw.avi",
    "football_violence__Football_Hooligans_Millwall_Compilation__MorningGlory1997__U-CsDQik3sw.avi",
    "football_violence__Footballs_Blood_Sport_prt_1__Tramppercy__WSCF2iLuRyk.avi",
    "Hooligans_violence__The_Best_Fans_in_the_World_Part_4_Hooligans__crvenobeli__3mXS25x.avi",
    "soccer_violence__MORTAL_SOCCER_Part_2__sha3booola__H6iKYprpB30.avi",
}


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


def inspect_video(model, path, actual_label):
    cap = cv2.VideoCapture(str(path))
    frames = []

    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if len(frames) < SEQUENCE_LENGTH:
        print("SKIPPED: fewer than 16 frames:", path.name)
        return

    max_start = len(frames) - SEQUENCE_LENGTH
    starts = np.linspace(
        0, max_start,
        num=min(5, max_start + 1),
        dtype=int
    )

    video_output = OUTPUT / path.stem
    video_output.mkdir(parents=True, exist_ok=True)

    probabilities = []

    print("\nVIDEO:", path.name)
    print("Actual label:", "VIOLENCE" if actual_label else "NON-VIOLENCE")
    print("Frames:", len(frames), "| FPS:", round(fps, 2))

    for window_number, start in enumerate(starts, 1):
        selected = []

        for frame in frames[start:start + SEQUENCE_LENGTH]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            selected.append(rgb)

        array = np.asarray(selected).copy()
        tensor = torch.from_numpy(array)
        tensor = tensor.permute(0, 3, 1, 2).float().div(255.0)
        tensor = tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(tensor)
                probability = torch.softmax(logits, dim=1)[0, 1].item()

        probabilities.append(probability)

        middle_index = start + SEQUENCE_LENGTH // 2
        middle_frame = frames[middle_index].copy()

        timestamp = middle_index / fps if fps > 0 else 0
        label = f"Window {window_number} | Violence {probability:.3f} | {timestamp:.1f}s"

        cv2.putText(
            middle_frame, label, (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 255), 2
        )

        output_file = video_output / f"window_{window_number}.jpg"
        cv2.imwrite(str(output_file), middle_frame)

        print(
            f"Window {window_number}: "
            f"start frame={start}, "
            f"middle time={timestamp:.2f}s, "
            f"violence probability={probability:.3f}"
        )

    print("Average probability:", round(float(np.mean(probabilities)), 3))
    print("Saved frames:", video_output)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model = FightCNNLSTMNet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Device:", DEVICE)
    print("Checkpoint epoch:", checkpoint["epoch"])

    found = 0

    for category, label in [("NonViolence", 0), ("Violence", 1)]:
        folder = ROOT / category

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".avi", ".mp4", ".mkv"}:
                continue

            if path.name not in MISCLASSIFIED:
                continue

            inspect_video(model, path, label)
            found += 1

    print("\nInspection complete.")
    print("Videos inspected:", found)
    print("Output folder:", OUTPUT.resolve())


if __name__ == "__main__":
    main()

