
from pathlib import Path
import csv

import cv2
import numpy as np
import torch

from fight_resnet_lstm import FightResNetLSTM

ROOT = Path(
    r"E:\Projects\dataset\real life violence situations\Real Life Violence Dataset\NonViolence"
)

CHECKPOINT = Path("models/fight_resnet_lstm_finetuned.pth")
OUTPUT = Path("models/kaggle_nonviolence_test")

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 128
WINDOWS = 5

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VIDEOS = [
    "NV_71.mp4",
    "NV_259.mp4",
    "NV_590.mp4",
    "NV_320.mp4",
    "NV_642.mp4",
    "NV_534.mp4",
    "NV_747.mp4",
    "NV_422.mp4",
    "NV_424.mp4",
    "NV_128.mp4",
    "NV_856.mp4",
    "NV_970.mp4",
    "NV_677.mp4",
    "NV_617.mp4",
    "NV_450.mp4",
]


def load_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []

    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    return frames, fps


def preprocess_window(frames):
    processed = []

    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(
            rgb,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )
        processed.append(rgb.astype(np.float32) / 255.0)

    array = np.asarray(processed, dtype=np.float32)
    array = (array - MEAN) / STD

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(0, 3, 1, 2)

    return tensor.unsqueeze(0).to(DEVICE)


def test_video(model, path):
    frames, fps = load_video_frames(path)

    if len(frames) < SEQUENCE_LENGTH:
        print("SKIPPED:", path.name, "- insufficient frames")
        return None

    max_start = len(frames) - SEQUENCE_LENGTH

    starts = np.linspace(
        0,
        max_start,
        num=min(WINDOWS, max_start + 1),
        dtype=int
    )

    probabilities = []

    print("\n" + "=" * 60)
    print("VIDEO:", path.name)
    print("FRAMES:", len(frames))

    video_output = OUTPUT / path.stem
    video_output.mkdir(parents=True, exist_ok=True)

    for number, start in enumerate(starts, 1):
        selected = frames[start:start + SEQUENCE_LENGTH]
        tensor = preprocess_window(selected)

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(tensor)
                probability = torch.softmax(
                    logits, dim=1
                )[0, 1].item()

        probabilities.append(probability)

        middle_index = start + SEQUENCE_LENGTH // 2
        middle_frame = frames[middle_index].copy()

        timestamp = middle_index / fps if fps > 0 else 0

        label = f"Window {number} | Violence {probability:.3f}"

        cv2.putText(
            middle_frame,
            label,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imwrite(
            str(video_output / f"window_{number}.jpg"),
            middle_frame
        )

        print(
            f"Window {number}: "
            f"probability={probability:.6f}, "
            f"time={timestamp:.2f}s"
        )

    average = float(np.mean(probabilities))

    print("AVERAGE:", round(average, 6))
    print("PREDICTION:", "VIOLENCE" if average >= 0.5 else "NON-VIOLENCE")

    return {
        "video": path.name,
        "window_1": probabilities[0],
        "window_2": probabilities[1] if len(probabilities) > 1 else "",
        "window_3": probabilities[2] if len(probabilities) > 2 else "",
        "window_4": probabilities[3] if len(probabilities) > 3 else "",
        "window_5": probabilities[4] if len(probabilities) > 4 else "",
        "average": average,
        "prediction": "VIOLENCE" if average >= 0.5 else "NON-VIOLENCE",
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = FightResNetLSTM().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Testing normal videos:", len(VIDEOS))

    results = []

    for filename in VIDEOS:
        path = ROOT / filename

        if not path.exists():
            print("\nFILE NOT FOUND:", filename)
            continue

        result = test_video(model, path)

        if result is not None:
            results.append(result)

    if results:
        csv_path = OUTPUT / "results.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    false_positives = sum(
        row["prediction"] == "VIOLENCE" for row in results
    )

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("Videos evaluated:", len(results))
    print("False positives:", false_positives)
    print(
        "False positive rate:",
        f"{false_positives / len(results) * 100:.2f}%"
        if results else "N/A"
    )
    print("Results CSV:", (OUTPUT / "results.csv").resolve())


if __name__ == "__main__":
    main()
