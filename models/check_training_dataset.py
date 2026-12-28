from pathlib import Path
import cv2
from collections import Counter

root = Path(r"E:\Projects\dataset")
extensions = {".avi", ".mp4", ".mkv"}

for folder_num in range(1, 6):
    print(f"\n========== FOLDER {folder_num} ==========")

    for category in ["NonViolence", "Violence"]:
        folder = root / str(folder_num) / category
        videos = [p for p in folder.iterdir() if p.suffix.lower() in extensions]

        unreadable = []
        durations = []

        for video in videos:
            cap = cv2.VideoCapture(str(video))
            opened = cap.isOpened()
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            if not opened or frames <= 0 or fps <= 0:
                unreadable.append(video.name)
            else:
                durations.append(frames / fps)

        print(f"{category}: {len(videos)} videos")
        print(f"Unreadable: {len(unreadable)}")
        if durations:
            print(f"Average duration: {sum(durations)/len(durations):.2f} seconds")

        for name in unreadable:
            print("  FAILED:", name)

print("\nDATASET CHECK COMPLETE")
