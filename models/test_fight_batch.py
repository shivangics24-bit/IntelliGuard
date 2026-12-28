import cv2
import numpy as np
from collections import Counter
from pathlib import Path
from ultralytics import YOLO

VIDEO_DIR = Path(r"E:\Projects\dataset\1\Violence")
MODEL_PATH = "models/fight_yolo_nano.pt"

model = YOLO(MODEL_PATH)
videos = sorted(VIDEO_DIR.glob("*.avi"))[:5]

if not videos:
    print("No AVI videos found.")
    raise SystemExit

print(f"\nTesting {len(videos)} normal videos...\n")

for video_path in videos:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print(f"Could not read: {video_path.name}")
        cap.release()
        continue

    sample_frames = np.linspace(
        0, total_frames - 1, min(30, total_frames), dtype=int
    )

    counts = Counter()
    frames_with_detections = 0
    frames_with_violence = 0
    frames_with_nonviolence = 0

    for frame_number in sample_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        success, frame = cap.read()

        if not success:
            continue

        results = model.predict(
            frame,
            imgsz=640,
            conf=0.25,
            device=0,
            verbose=False
        )

        detected_classes = set()

        for result in results:
            if result.boxes is None:
                continue

            for class_id in result.boxes.cls.tolist():
                class_name = model.names[int(class_id)]
                counts[class_name] += 1
                detected_classes.add(class_name)

        if detected_classes:
            frames_with_detections += 1

        if "violence" in detected_classes:
            frames_with_violence += 1

        if "non_violence" in detected_classes:
            frames_with_nonviolence += 1

    cap.release()

    print("=" * 65)
    print(f"VIDEO: {video_path.name}")
    print(f"Total frames: {total_frames}")
    print(f"Frames sampled: {len(sample_frames)}")
    print(f"Frames with detections: {frames_with_detections}")
    print(f"Frames with VIOLENCE: {frames_with_violence}")
    print(f"Frames with NON-VIOLENCE: {frames_with_nonviolence}")
    print(f"Detection counts: {dict(counts)}")

print("\nNORMAL VIDEO TEST COMPLETE.")

