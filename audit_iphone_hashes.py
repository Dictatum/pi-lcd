import os
import csv
import hashlib
from collections import Counter, defaultdict

folder = r"C:\Users\neoma\Downloads\dataset_clean_sound"
out = r"D:\Shool\ECHORIPEN_AIOT\artifacts\iphone_hash_audit.csv"

valid_labels = {"unripe", "ripe", "overripe"}
records = []
invalid_files = []

if not os.path.isdir(folder):
    raise SystemExit(f"Dataset folder not found: {folder}")

for name in sorted(os.listdir(folder)):
    if not name.lower().endswith((".m4a", ".wav", ".mp3", ".aac", ".flac")):
        continue

    if "_iphone" not in name.lower():
        continue

    stem = os.path.splitext(name)[0]
    parts = stem.lower().split("_")

    if len(parts) >= 4 and parts[-1] == "iphone":
        candidate = parts[-2]
    else:
        candidate = ""

    label = candidate if candidate in valid_labels else ""

    if not label:
        invalid_files.append(name)
        continue

    path = os.path.join(folder, name)
    digest = hashlib.sha256()

    try:
        with open(path, "rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        print(f"Could not read {name}: {error}")
        invalid_files.append(name)
        continue

    records.append({
        "File": name,
        "Hash": digest.hexdigest(),
        "Label": label
    })

os.makedirs(os.path.dirname(out), exist_ok=True)

with open(out, "w", newline="", encoding="utf-8-sig") as audit_file:
    writer = csv.DictWriter(
        audit_file,
        fieldnames=["File", "Hash", "Label"]
    )
    writer.writeheader()
    writer.writerows(records)

groups = defaultdict(list)

for record in records:
    groups[record["Hash"]].append(record)

duplicate_groups = {
    file_hash: rows
    for file_hash, rows in groups.items()
    if len(rows) > 1
}

conflicts = {
    file_hash: rows
    for file_hash, rows in groups.items()
    if len({row["Label"] for row in rows}) > 1
}

counts = Counter(record["Label"] for record in records)

print("\n=== ECHORIPEN IPHONE AUDIO AUDIT ===")
print(f"Valid recordings: {len(records)}")
print(f"Unique hashes: {len(groups)}")
print(f"Duplicate hash groups: {len(duplicate_groups)}")
print(f"Conflicting hash groups: {len(conflicts)}")
print(f"Invalid filenames: {len(invalid_files)}")

for label in ("unripe", "ripe", "overripe"):
    print(f"{label}: {counts[label]}")

if invalid_files:
    print("\nInvalid filenames:")
    for name in invalid_files:
        print(f"  {name}")

print(f"\nAudit saved to: {out}")