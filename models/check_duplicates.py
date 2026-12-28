from pathlib import Path
from collections import defaultdict
import hashlib

root = Path(r"E:\Projects\dataset")
groups = defaultdict(list)

for folder_num in range(1, 6):
    for category in ["NonViolence", "Violence"]:
        folder = root / str(folder_num) / category

        for path in folder.iterdir():
            if path.suffix.lower() not in {".avi", ".mp4", ".mkv"}:
                continue

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            groups[digest].append((folder_num, category, path.name))

duplicates = {key: value for key, value in groups.items() if len(value) > 1}

print("Unique video files:", len(groups))
print("Duplicate groups:", len(duplicates))

for entries in duplicates.values():
    print("\nDUPLICATE:")
    for folder, category, name in entries:
        print(f"  Folder {folder} | {category} | {name}")

print("\nDUPLICATE CHECK COMPLETE")
