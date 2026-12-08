import csv, os

source = r"D:\Shool\ECHORIPEN_AIOT\artifacts\iphone_hash_audit.csv"
output = r"D:\Shool\ECHORIPEN_AIOT\artifacts\iphone_training_manifest.csv"
excluded = {"durian_162_unripe_iphone.m4a"}

with open(source, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

eligible = [
    row for row in rows
    if row["File"] not in excluded
    and row["Label"].lower() in {"unripe", "ripe", "overripe"}
    and os.path.isfile(os.path.join(
        r"C:\Users\neoma\Downloads\dataset_clean_sound", row["File"]
    ))
]

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["File", "Hash", "Label"])
    writer.writeheader()
    writer.writerows(eligible)

from collections import Counter
counts = Counter(row["Label"].lower() for row in eligible)

print("Eligible recordings:", len(eligible))
print("Excluded for label verification:", len(rows) - len(eligible))
for label in ("unripe", "ripe", "overripe"):
    print(f"{label}: {counts[label]}")
print("Manifest:", output)
