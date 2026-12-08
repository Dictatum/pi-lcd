import csv
import os

output_dir = r"D:\Shool\ECHORIPEN_AIOT\artifacts"
output_path = os.path.join(output_dir, "training_exclusion_list.csv")

rows = [
    {
        "filename": "durian_162_unripe_iphone.m4a",
        "original_filename": "162-2-or.m4a",
        "sample_num": "162",
        "source": "iPhone",
        "current_label": "unripe",
        "reason": "Filename suggests overripe but metadata says unripe",
        "status": "Exclude until verified"
    }
]

fields = [
    "filename",
    "original_filename",
    "sample_num",
    "source",
    "current_label",
    "reason",
    "status"
]

with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Training exclusion list created.")
print("Entries:", len(rows))
print("Saved to:", output_path)
