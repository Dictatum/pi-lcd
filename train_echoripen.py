
import os
import re
import json
import subprocess
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import librosa
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path(r"D:\Shool\ECHORIPEN_AIOT")
AUDIO_DIR = Path(r"C:\Users\neoma\Downloads\dataset_clean_sound")
MANIFEST = BASE / "artifacts" / "iphone_training_manifest.csv"

FFMPEG = (
    BASE
    / ".venv"
    / "Lib"
    / "site-packages"
    / "imageio_ffmpeg"
    / "binaries"
    / "ffmpeg-win-x86_64-v7.1.exe"
)

OUT = BASE / "artifacts" / "echoripen_model"

SAMPLE_RATE = 22050
N_MFCC = 40
TIME_BINS = 128
EPOCHS = 30
BATCH_SIZE = 8

CLASS_NAMES = {"unripe", "ripe", "overripe"}
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERIFY REQUIRED PATHS
# ============================================================

for required_path in (BASE, AUDIO_DIR, MANIFEST, FFMPEG):
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required path does not exist: {required_path}"
        )

print("=" * 60)
print("ECHORIPEN TRAINING")
print("=" * 60)
print("Dataset:", AUDIO_DIR)
print("Manifest:", MANIFEST)
print("FFmpeg:", FFMPEG)
print("Output:", OUT)


# ============================================================
# 3. LOAD AND VALIDATE MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

required_columns = {"File", "Label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "Manifest must contain these columns: File, Label. "
        f"Found columns: {list(df.columns)}"
    )

df["File"] = df["File"].astype(str).str.strip()
df["label_clean"] = df["Label"].astype(str).str.strip().str.lower()

df = df[df["label_clean"].isin(CLASS_NAMES)].copy()

if df.empty:
    raise RuntimeError("The manifest contains no valid labeled recordings.")

# Resolve each manifest filename to an audio file.
audio_paths = []
missing_files = []

for filename in df["File"]:
    direct_path = AUDIO_DIR / filename

    if direct_path.is_file():
        audio_paths.append(str(direct_path))
    else:
        audio_paths.append(None)
        missing_files.append(filename)

df["audio_path"] = audio_paths

if missing_files:
    print(f"\nMissing audio files: {len(missing_files)}")

    pd.DataFrame({"File": missing_files}).to_csv(
        OUT / "missing_audio_files.csv",
        index=False
    )

df = df[df["audio_path"].notna()].copy()
df.reset_index(drop=True, inplace=True)

if df.empty:
    raise RuntimeError(
        "No manifest audio files were found in AUDIO_DIR."
    )

print("\nManifest files found:", len(df))
print("\nClass counts before audio decoding:")
print(df["label_clean"].value_counts().to_string())

missing_classes = CLASS_NAMES - set(df["label_clean"])

if missing_classes:
    raise RuntimeError(
        f"Missing classes in manifest: {sorted(missing_classes)}"
    )


# ============================================================
# 4. AUDIO FEATURE EXTRACTION
# ============================================================

def extract_features(audio_path):
    """
    Decode an audio file to mono float32 PCM at SAMPLE_RATE,
    extract MFCCs, and resize to N_MFCC x TIME_BINS.
    """

    command = [
        str(FFMPEG),
        "-nostdin",
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        error_text = result.stderr.decode(
            "utf-8", errors="replace"
        )
        raise RuntimeError(
            f"FFmpeg decoding failed: {error_text[:500]}"
        )

    if len(result.stdout) < 4096:
        raise RuntimeError(
            "Decoded audio is empty or too short."
        )

    audio = np.frombuffer(
        result.stdout,
        dtype=np.float32
    ).copy()

    if audio.size < 1024:
        raise RuntimeError("Audio contains too few samples.")

    if not np.all(np.isfinite(audio)):
        raise RuntimeError("Audio contains non-finite samples.")

    if np.max(np.abs(audio)) < 1e-8:
        raise RuntimeError("Audio is silent.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=2048,
        hop_length=512,
    )

    # Resize the time axis to a fixed length.
    old_positions = np.linspace(
        0, 1, mfcc.shape[1]
    )
    new_positions = np.linspace(
        0, 1, TIME_BINS
    )

    fixed = np.stack([
        np.interp(new_positions, old_positions, row)
        for row in mfcc
    ])

    if not np.all(np.isfinite(fixed)):
        raise RuntimeError("MFCC features contain invalid values.")

    return fixed.astype(np.float32)


# ============================================================
# 5. EXTRACT FEATURES AND ASSIGN PROVISIONAL GROUPS
# ============================================================

features = []
labels = []
groups = []
failures = []

for i, row in enumerate(df.itertuples(index=False), start=1):
    path = row.audio_path
    label = row.label_clean

    try:
        feature = extract_features(path)

        # Prefer a supplied ID column if the manifest has one.
        # Otherwise, use the numeric filename prefix as a
        # PROVISIONAL group to reduce possible data leakage.
        id_col = next(
            (
                column for column in (
                    "fruitid",
                    "fruit_id",
                    "fruit",
                    "groupid",
                )
                if hasattr(row, column)
                and pd.notna(getattr(row, column))
                and str(getattr(row, column)).strip()
            ),
            None,
        )

        if id_col:
            group_id = str(getattr(row, id_col)).strip()
        else:
            match = re.match(
                r"^durian_(\d+)_",
                Path(path).name,
                flags=re.IGNORECASE,
            )

            group_id = (
                match.group(1)
                if match
                else Path(path).stem
            )

        features.append(feature)
        labels.append(label)
        groups.append(group_id)

        print(
            f"[{i}/{len(df)}] OK: "
            f"{Path(path).name} ({label})"
        )

    except Exception as exc:
        failures.append({
            "file": str(path),
            "label": label,
            "error": str(exc),
        })

        print(
            f"[{i}/{len(df)}] FAILED: "
            f"{Path(path).name}: {exc}"
        )

if failures:
    pd.DataFrame(failures).to_csv(
        OUT / "audio_decode_failures.csv",
        index=False,
    )
    print("\nDecode failures:", len(failures))

if len(features) < 15:
    raise RuntimeError(
        f"Only {len(features)} recordings decoded successfully. "
        "Fix the audio decoding problems before training."
    )

X = np.asarray(features, dtype=np.float32)[..., np.newaxis]
labels = np.asarray(labels)
groups = np.asarray(groups)

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

if len(encoder.classes_) != 3:
    raise RuntimeError(
        "Not all three classes survived audio processing."
    )

print("\nSuccessfully decoded:", len(X))
print("Feature tensor shape:", X.shape)
print("Class order:", encoder.classes_.tolist())
print("Unique provisional groups:", len(np.unique(groups)))


# ============================================================
# 6. GROUP-AWARE TRAIN / VALIDATION / TEST SPLITS
# ============================================================

# Approximate proportions:
# Training:    68%
# Validation:  12%
# Testing:     20%
#
# The validation set is separated from the training set using
# group identifiers. No provisional group should cross partitions.

ALL_CLASSES = set(range(len(encoder.classes_)))


def has_all_classes(indices):
    return set(np.unique(y[indices])) == ALL_CLASSES


# First, find a test split containing every class in both sets.
test_splitter = GroupShuffleSplit(
    n_splits=1000,
    test_size=0.20,
    random_state=RANDOM_SEED,
)

trainval_idx = None
test_idx = None

for candidate_trainval, candidate_test in test_splitter.split(
    X, y, groups
):
    if (
        has_all_classes(candidate_trainval)
        and has_all_classes(candidate_test)
    ):
        trainval_idx = candidate_trainval
        test_idx = candidate_test
        break

if trainval_idx is None:
    raise RuntimeError(
        "Could not create a group-aware train/test split with "
        "all three classes in both sets. More representative "
        "labeled groups may be needed."
    )


# Next, split the remaining groups into training and validation.
# A 0.15 validation share of the remaining 80% is approximately
# 12% of the complete dataset.
validation_splitter = GroupShuffleSplit(
    n_splits=1000,
    test_size=0.15,
    random_state=RANDOM_SEED + 1,
)

train_idx = None
val_idx = None

for candidate_train, candidate_val in validation_splitter.split(
    X[trainval_idx],
    y[trainval_idx],
    groups[trainval_idx],
):
    actual_train = trainval_idx[candidate_train]
    actual_val = trainval_idx[candidate_val]

    if (
        has_all_classes(actual_train)
        and has_all_classes(actual_val)
    ):
        train_idx = actual_train
        val_idx = actual_val
        break

if train_idx is None:
    raise RuntimeError(
        "Could not create a group-aware training/validation split "
        "with all three classes. More representative labeled "
        "groups may be needed."
    )

# Confirm there is no group overlap.
train_groups = set(groups[train_idx])
val_groups = set(groups[val_idx])
test_groups = set(groups[test_idx])

if train_groups & val_groups:
    raise RuntimeError("Group leakage detected: train vs validation.")

if train_groups & test_groups:
    raise RuntimeError("Group leakage detected: train vs test.")

if val_groups & test_groups:
    raise RuntimeError("Group leakage detected: validation vs test.")

X_train, X_val, X_test = (
    X[train_idx],
    X[val_idx],
    X[test_idx],
)

y_train, y_val, y_test = (
    y[train_idx],
    y[val_idx],
    y[test_idx],
)

print("\n=== DATA SPLIT SUMMARY ===")

for name, indices in (
    ("Training", train_idx),
    ("Validation", val_idx),
    ("Testing", test_idx),
):
    counts = Counter(labels[indices])

    print(
        f"{name}: {len(indices)} recordings, "
        f"{len(np.unique(groups[indices]))} groups"
    )

    for class_name in encoder.classes_:
        print(f"  {class_name}: {counts[class_name]}")

print("\nGroup overlap check: PASSED")


# ============================================================
# 7. NORMALIZE USING TRAINING DATA ONLY
# ============================================================

mean = X_train.mean(
    axis=(0, 1, 2),
    keepdims=True,
)

std = X_train.std(
    axis=(0, 1, 2),
    keepdims=True,
)

std = np.maximum(std, 1e-6)

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

np.savez(
    OUT / "mfcc_normalization.npz",
    mean=mean,
    std=std,
)

print("\nSaved MFCC normalization parameters.")


# ============================================================
# 8. BUILD THE CNN MODEL
# ============================================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(N_MFCC, TIME_BINS, 1)
    ),

    tf.keras.layers.Conv2D(
        16,
        kernel_size=(3, 3),
        activation="relu",
        padding="same",
    ),
    tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    tf.keras.layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same",
    ),
    tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        32,
        activation="relu",
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax",
    ),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()


# ============================================================
# 9. HANDLE CLASS IMBALANCE
# ============================================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)

class_weights = {
    int(class_index): float(weight)
    for class_index, weight in zip(
        np.unique(y_train),
        class_weights_array,
    )
}

print("\nClass weights:", class_weights)


# ============================================================
# 10. TRAIN THE MODEL
# ============================================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
    ),
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1,
)

pd.DataFrame(history.history).to_csv(
    OUT / "training_history.csv",
    index=False,
)


# ============================================================
# 11. EVALUATE ON THE HELD-OUT TEST SET
# ============================================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0,
)

probabilities = model.predict(
    X_test,
    verbose=0,
)

predictions = np.argmax(
    probabilities,
    axis=1,
)

report_text = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0,
)

report_dict = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0,
    output_dict=True,
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
)

print("\n=== HELD-OUT TEST RESULTS ===")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
print("\nClassification report:")
print(report_text)

print("\nConfusion matrix:")
print(matrix)

pd.DataFrame(
    matrix,
    index=encoder.classes_,
    columns=encoder.classes_,
).to_csv(
    OUT / "confusion_matrix.csv"
)

with open(
    OUT / "classification_report.json",
    "w",
    encoding="utf-8",
) as report_file:
    json.dump(
        {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
            "classification_report": report_dict,
        },
        report_file,
        indent=2,
    )


# ============================================================
# 12. SAVE THE KERAS MODEL AND CLASS LABELS
# ============================================================

keras_path = OUT / "echoripen_model.keras"
model.save(keras_path)

labels_path = OUT / "labels.json"

with open(
    labels_path,
    "w",
    encoding="utf-8",
) as labels_file:
    json.dump(
        encoder.classes_.tolist(),
        labels_file,
        indent=2,
    )


# ============================================================
# 13. CONVERT TO TENSORFLOW LITE
# ============================================================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

tflite_path = OUT / "echoripen_model.tflite"

with open(tflite_path, "wb") as model_file:
    model_file.write(tflite_model)


# ============================================================
# 14. FINISH
# ============================================================

print("\n" + "=" * 60)
print("ECHORIPEN TRAINING COMPLETED")
print("=" * 60)

print(f"Keras model: {keras_path}")
print(f"TFLite model: {tflite_path}")
print(f"Class labels: {labels_path}")
print(f"Normalization: {OUT / 'mfcc_normalization.npz'}")
print(f"Confusion matrix: {OUT / 'confusion_matrix.csv'}")
print(f"Training history: {OUT / 'training_history.csv'}")
print(f"Test accuracy: {test_accuracy:.4f}")
print("\nDo not deploy the model until the test results are reviewed.")
