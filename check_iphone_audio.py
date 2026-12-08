import csv
import os

metadata = r"C:\Users\neoma\Downloads\dataset_clean_sound\metadata.csv"

with open(metadata, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

checked = set()
mismatches = []

for row in rows:
    name = row.get("iphone_original", "").strip()
    label = row.get("ripeness", "").strip().lower()

    if not name:
        continue

    key = (name, label)
    if key in checked:
        continue
    checked.add(key)

    filename = os.path.basename(name).lower()
    code = filename.rsplit(".", 1)[0].split("-")[-1]

    expected = {
        "un": "unripe",
        "ri": "ripe",
        "or": "overripe"
    }.get(code)

    if expected and expected != label:
        mismatches.append((name, label, expected))

print("Unique filename-label pairs checked:", len(checked))
print("Potential label mismatches:", len(mismatches))

for name, label, expected in mismatches:
    print(f"{name} | Metadata: {label} | Filename suggests: {expected}")