import cv2
from ultralytics import YOLO
from collections import Counter
import numpy as np

video_path = r"E:\Projects\dataset\noraml_test.avi"

model = YOLO("models/fight_yolo_nano.pt")
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video")
    raise SystemExit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
sample_frames = np.linspace(0, total_frames - 1, 30, dtype=int)

counts = Counter()
frames_with_detections = 0

for frame_number in sample_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
    ret, frame = cap.read()

    if not ret:
        continue

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.25,
        device=0,
        verbose=False
    )

    found = False

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            counts[class_name] += 1
            found = True

            print(
                f"Frame {frame_number}: "
                f"{class_name} ({confidence:.3f})"
            )

    if found:
        frames_with_detections += 1

cap.release()

print("\n========== FULL VIDEO TEST ==========")
print("Total video frames:", total_frames)
print("Frames sampled:", len(sample_frames))
print("Frames with detections:", frames_with_detections)
print("Detection counts:", dict(counts))
print("====================================")



