import cv2
from pathlib import Path

source = Path(r"E:\Projects\dataset\real life violence situations\Real Life Violence Dataset\NonViolence")

output = Path("models/nonviolence_sample_review")
output.mkdir(parents=True, exist_ok=True)

videos = [
    "NV_71.mp4", "NV_259.mp4", "NV_590.mp4",
    "NV_320.mp4", "NV_642.mp4", "NV_534.mp4",
    "NV_747.mp4", "NV_422.mp4", "NV_424.mp4",
    "NV_128.mp4", "NV_856.mp4", "NV_970.mp4",
    "NV_677.mp4", "NV_617.mp4", "NV_450.mp4"
]

for name in videos:
    path = source / name
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print("Could not open:", name)
        continue

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        print("No frames:", name)
        cap.release()
        continue

    for percentage in [0.2, 0.5, 0.8]:
        frame_number = min(int(total * percentage), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if success:
            output_name = f"{Path(name).stem}_{int(percentage*100)}.jpg"
            cv2.imwrite(str(output / output_name), frame)

    cap.release()
    print("Processed:", name)

print("\nSaved images to:", output.resolve())
