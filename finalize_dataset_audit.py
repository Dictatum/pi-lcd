import csv
from collections import defaultdict, Counter
from pathlib import Path

project = Path(r"D:\Shool\ECHORIPEN_AIOT")
audit_file = project / "artifacts" / "dataset_hash_audit.csv"
output_dir = project / "artifacts"

with audit_file.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

hash_labels = defaultdict(set)
hash_records = defaultdict(list)

for row in rows:
    h = row["Hash"].strip().upper()
    label = row["Label"].strip().lower()
    if h:
        hash_labels[h].add(label)
        hash_records[h].append(row)

conflicts = {h for h, labels in hash_labels.items() if len(labels) > 1}

conflict_rows = []
for h in sorted(conflicts):
    for row in hash_records[h]:
        conflict_rows.append({
            "Hash": h,
            "LabelsForHash": ";".join(sorted(hash_labels[h])),
            "FruitID": row["FruitID"],
            "Label": row["Label"],
            "File": row["File"],
        })

candidates = [
    row for row in rows
    if row["Hash"].strip().upper()
    and row["Hash"].strip().upper() not in conflicts
]

def write_csv(path, data, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)

write_csv(
    output_dir / "android_hash_conflicts_detailed.csv",
    conflict_rows,
    ["Hash", "LabelsForHash", "FruitID", "Label", "File"],
)

write_csv(
    output_dir / "android_nonconflicting_candidates.csv",
    candidates,
    ["FruitID", "Label", "File", "Hash"],
)

counts = Counter(r["Label"].strip().lower() for r in candidates)

print("AUDIT COMPLETE")
print("Original records:", len(rows))
print("Conflicting hashes:", len(conflicts))
print("Records affected:", len(conflict_rows))
print("Candidate records:", len(candidates))
print("Candidate class counts:")
for label in ("unripe", "ripe", "overripe"):
    print(f"  {label}: {counts[label]}")

print("Reports saved in:", output_dir)