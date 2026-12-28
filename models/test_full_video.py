import cv2
from collections import Counter
from ultralytics import YOLO

video_path = r"E:\Projects\dataset\1\Violence\balcony_football_violence__British_Football_Hooligans_Mix_3__MorningGlory1997__kW23lUV6oFk.avi"

model = YOLO("models/fight_yolo_nano.pt")
cap = cv2.VideoCapture(video_path)

counts = Counter()
violence_frames = 0
nonviolence_frames = 0
frames_with_detections = 0
total = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    total += 1
    results = model.predict(frame, imgsz=640, conf=0.10, device=0, verbose=False)

    detected = set()
    for result in results:
        if result.boxes is not None:
            for class_id in result.boxes.cls.tolist():
                name = model.names[int(class_id)]
                counts[name] += 1
                detected.add(name)

    if detected:
        frames_with_detections += 1
    if "violence" in detected:
        violence_frames += 1
    if "non_violence" in detected:
        nonviolence_frames += 1

cap.release()

print("\n========== FULL FRAME TEST ==========")
print("Frames processed:", total)
print("Frames with detections:", frames_with_detections)
print("Frames labelled VIOLENCE:", violence_frames)
print("Frames labelled NON-VIOLENCE:", nonviolence_frames)
print("Detection counts:", dict(counts))
print("=====================================")
