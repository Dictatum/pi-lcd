"""
Test ECHORIPEN RPi 4 TFLite pipeline against .wav files from Dictatum/pi-lcd datasets.
Usage (on RPi 4 or any machine with librosa + tflite-runtime):
  python test_dataset.py /path/to/pi-lcd/dataset
"""
import sys
from pathlib import Path
import librosa  # type: ignore[import-not-found]
from server import run_tflite, SR

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_dataset.py <path-to-wav-folder-or-file>")
        sys.exit(1)
    target = Path(sys.argv[1])
    files = [target] if target.is_file() else sorted(target.rglob("*.wav"))
    if not files:
        print(f"No .wav files found in {target}")
        sys.exit(1)

    for f in files[:25]:
        audio, _ = librosa.load(str(f), sr=SR, mono=True)
        best, conf, scores = run_tflite(audio)
        print(f"{f.name:35s} -> {best:9s} ({conf*100:5.1f}%) | {scores}")

if __name__ == "__main__":
    main()
