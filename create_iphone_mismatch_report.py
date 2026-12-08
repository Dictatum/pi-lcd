import csv
import os

metadata_path = r"C:\Users\neoma\Downloads\dataset_clean_sound\metadata.csv"
output_dir = r"D:\Shool\ECHORIPEN_AIOT\artifacts"
output_path = os.path.join(output_dir, "iphone_label_mismatch_report.csv")

expected_labels = {
    "un": "unripe",
    "ri": "ripe",
    "or": "overripe"
}

os.makedirs(output_dir, exist_ok=True)
mismatches = []
checked = set()

with open(metadata_path, "r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        filename = os.path.basename(row.get("iphone_original", "").strip())
        metadata_label = row.get("ripeness", "").strip().lower()

        if not filename or not metadata_label:
            continue

        stem = os.path.splitext(filename.lower())[0]
        expected = expected_labels.get(stem.split("-")[-1])

        if expected is None:
            continue

        key = (filename.lower(), metadata_label)
        if key in checked:
            continue
        checked.add(key)

        if metadata_label != expected:
            mismatches.append({
                "sample_num": row.get("sample_num", ""),
                "iphone_original": filename,
                "metadata_label": metadata_label,
                "filename_suggested_label": expected,
                "status": "Needs verification"
            })

os.makedirs(output_dir, exist_ok=True)

fields = [
    "sample_num",
    "iphone_original",
    "metadata_label",
    "filename_suggested_label",
    "status"
]

with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(mismatches)

print("Audit completed.")
print("Unique filename-label pairs checked:", len(checked))
print("Potential mismatches:", len(mismatches))
print("Report saved to:", output_path)

for item in mismatches:
    print(
        item["iphone_original"],
        "| Metadata:", item["metadata_label"],
        "| Filename suggests:", item["filename_suggested_label"]
    )
