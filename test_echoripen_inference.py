
from pathlib import Path
import json
import subprocess

import numpy as np
import librosa
import tensorflow as tf

BASE = Path(r"D:\Shool\ECHORIPEN_AIOT")
AUDIO_DIR = Path(r"C:\Users\neoma\Downloads\dataset_clean_sound")
MODEL_DIR = BASE / "artifacts" / "echoripen_model"

FFMPEG = (
    BASE / ".venv" / "Lib" / "site-packages" /
    "imageio_ffmpeg" / "binaries" /
    "ffmpeg-win-x86_64-v7.1.exe"
)

MODEL = MODEL_DIR / "echoripen_model.tflite"
NORM = MODEL_DIR / "mfcc_normalization.npz"
LABELS = MODEL_DIR / "labels.json"

# Find an available recording.
audio_files = sorted(
    list(AUDIO_DIR.rglob("*.m4a")) +
    list(AUDIO_DIR.rglob("*.wav"))
)

if not audio_files:
    raise FileNotFoundError(f"No WAV or M4A files found in {AUDIO_DIR}")

audio_path = audio_files[0]
print("Testing audio:", audio_path.name)

# Decode using the same FFmpeg settings as training.
result = subprocess.run(
    [
        str(FFMPEG), "-nostdin", "-hide_banner",
        "-loglevel", "error",
        "-i", str(audio_path),
        "-vn", "-ac", "1", "-ar", "22050",
        "-f", "f32le", "pipe:1"
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    check=False
)

if result.returncode != 0:
    raise RuntimeError(result.stderr.decode(errors="replace"))

audio = np.frombuffer(result.stdout, dtype="<f4").copy()

if len(audio) < 2048:
    raise RuntimeError("Recording is too short to process.")

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=22050,
    n_mfcc=40,
    n_fft=2048,
    hop_length=512
)

old_positions = np.linspace(0, 1, mfcc.shape[1])
new_positions = np.linspace(0, 1, 128)

features = np.stack([
    np.interp(new_positions, old_positions, row)
    for row in mfcc
]).astype(np.float32)

# Apply the exact saved training normalization.
normalization = np.load(NORM)
mean = normalization["mean"]
std = normalization["std"]

features = (features - mean.reshape(-1)[0]) / max(
    float(std.reshape(-1)[0]), 1e-6
)

input_data = features[np.newaxis, ..., np.newaxis].astype(np.float32)

# Run the exported TensorFlow Lite model.
interpreter = tf.lite.Interpreter(model_path=str(MODEL))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

expected_shape = tuple(input_details[0]["shape"])
if input_data.shape != expected_shape:
    raise RuntimeError(
        f"Input shape mismatch: expected {expected_shape}, "
        f"got {input_data.shape}"
    )

interpreter.set_tensor(input_details[0]["index"], input_data)
interpreter.invoke()

scores = interpreter.get_tensor(output_details[0]["index"])[0]

with open(LABELS, encoding="utf-8") as f:
    labels = json.load(f)

best = int(np.argmax(scores))

print("\nINFERENCE TEST COMPLETED")
print("Predicted class:", labels[best])
print("Model output scores:")

for label, score in zip(labels, scores):
    print(f"  {label}: {float(score):.4f}")
