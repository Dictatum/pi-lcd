
import csv
from pathlib import Path
import soundfile as sf

project = Path(r"D:\Shool\ECHORIPEN_AIOT")
source = Path.home() / "Downloads" / "dataset_clean_sound"
csv_path = project / "artifacts" / "dataset_clean_candidates.csv"
output_path = project / "artifacts" / "audio_properties.csv"

with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

results = []

for record in records:
    path = source / record["File"]

    try:
        info = sf.info(str(path))
        results.append({
            "file": record["File"],
            "label": record["Label"],
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "duration_seconds": round(info.duration, 2),
            "format": info.format,
            "subtype": info.subtype,
            "status": "OK",
        })
    except Exception as exc:
        results.append({
            "file": record["File"],
            "label": record["Label"],
            "sample_rate": "",
            "channels": "",
            "duration_seconds": "",
            "format": "",
            "subtype": "",
            "status": str(exc),
        })

if not results:
    raise SystemExit("No candidate records found. Check the CSV file.")

with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nFILES CHECKED: {len(results)}")
print(f"READABLE FILES: {sum(r['status'] == 'OK' for r in results)}")
print(f"UNREADABLE FILES: {sum(r['status'] != 'OK' for r in results)}")

for key in ("sample_rate", "channels", "duration_seconds"):
    values = sorted({
        str(r[key]) for r in results
        if r["status"] == "OK"
    })
    print(f"{key}: {', '.join(values)}")

print(f"\nDetailed report saved to: {output_path}")
