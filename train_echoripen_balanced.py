
import os
import re
import json
import subprocess
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import librosa
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# ECHORIPEN EXPERIMENT
# Existing deployed model is NOT overwritten.
# ============================================================

BASE = Path(r"D:\Shool\ECHORIPEN_AIOT")
AUDIO_DIR = Path(r"C:\Users\neoma\Downloads\dataset_clean_sound")
MANIFEST = BASE / "artifacts" / "iphone_training_manifest.csv"

FFMPEG = (
    BASE / ".venv" / "Lib" / "site-packages"
    / "imageio_ffmpeg" / "binaries"
    / "ffmpeg-win-x86_64-v7.1.exe"
)

OUT = BASE / "artifacts" / "echoripen_experiment_balanced_20261022"

SAMPLE_RATE = 22050
N_MFCC = 40
TIME_BINS = 128
EPOCHS = 80
BATCH_SIZE = 8
SEED = 42

CLASSES = {"unripe", "ripe", "overripe"}

OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

for p in (BASE, AUDIO_DIR, MANIFEST, FFMPEG):
    if not p.exists():
        raise FileNotFoundError(f"Missing required path: {p}")

print("=" * 65)
print("ECHORIPEN EXPERIMENT - SAFE OUTPUT DIRECTORY")
print("=" * 65)
print("Output:", OUT)

# ============================================================
# 1. LOAD MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

if not {"File", "Label"}.issubset(df.columns):
    raise ValueError("Manifest must contain File and Label columns.")

df["File"] = df["File"].astype(str).str.strip()
df["label_clean"] = df["Label"].astype(str).str.strip().str.lower()
df = df[df["label_clean"].isin(CLASSES)].copy()

df["audio_path"] = df["File"].map(
    lambda name: str(AUDIO_DIR / name)
    if (AUDIO_DIR / name).is_file()
    else None
)

missing = df[df["audio_path"].isna()]["File"].tolist()

if missing:
    pd.DataFrame({"File": missing}).to_csv(
        OUT / "missing_files.csv", index=False
    )

df = df[df["audio_path"].notna()].reset_index(drop=True)

if df.empty:
    raise RuntimeError("No usable audio files were found.")

print("\nRecordings:", len(df))
print(df["label_clean"].value_counts().to_string())

# ============================================================
# 2. EXTRACT MFCC FEATURES
# Keep preprocessing compatible with the Pi.
# ============================================================

def extract_features(audio_path):
    command = [
        str(FFMPEG),
        "-nostdin", "-v", "error",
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
        raise RuntimeError(
            result.stderr.decode("utf-8", errors="replace")[:400]
        )

    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()

    if audio.size < 1024 or not np.all(np.isfinite(audio)):
        raise ValueError("Audio is too short or invalid.")

    if np.max(np.abs(audio)) < 1e-8:
        raise ValueError("Audio is silent.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=2048,
        hop_length=512,
    )

    old_x = np.linspace(0, 1, mfcc.shape[1])
    new_x = np.linspace(0, 1, TIME_BINS)

    fixed = np.stack([
        np.interp(new_x, old_x, row)
        for row in mfcc
    ]).astype(np.float32)

    if not np.all(np.isfinite(fixed)):
        raise ValueError("Invalid MFCC values.")

    return fixed


features, labels, groups, filenames = [], [], [], []
failures = []

for i, row in enumerate(df.itertuples(index=False), 1):
    try:
        feature = extract_features(row.audio_path)

        # This grouping rule is provisional: numeric filename
        # prefixes must correspond to independent fruit/groups
        # for the split to be a valid leakage safeguard.
        match = re.match(
            r"^durian_(\d+)_",
            Path(row.audio_path).name,
            flags=re.IGNORECASE,
        )
        group = match.group(1) if match else Path(row.audio_path).stem

        features.append(feature)
        labels.append(row.label_clean)
        groups.append(group)
        filenames.append(Path(row.audio_path).name)

        print(f"[{i}/{len(df)}] Loaded {filenames[-1]}")

    except Exception as exc:
        failures.append({
            "file": row.File,
            "error": str(exc),
        })
        print(f"[{i}/{len(df)}] FAILED {row.File}: {exc}")

if failures:
    pd.DataFrame(failures).to_csv(
        OUT / "feature_failures.csv", index=False
    )

X = np.asarray(features, dtype=np.float32)[..., np.newaxis]
labels = np.asarray(labels)
groups = np.asarray(groups)
filenames = np.asarray(filenames)

if len(X) < 30:
    raise RuntimeError("Too few successfully decoded recordings.")

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

if len(encoder.classes_) != 3:
    raise RuntimeError("All three classes are required.")

print("\nFeature shape:", X.shape)
print("Class order:", encoder.classes_.tolist())

# ============================================================
# 3. GROUP-AWARE SPLITS
# Keep test set out of model/configuration selection.
# ============================================================

all_classes = set(range(len(encoder.classes_)))

def contains_all_classes(indices):
    return set(np.unique(y[indices])) == all_classes

test_splitter = GroupShuffleSplit(
    n_splits=2000,
    test_size=0.20,
    random_state=SEED,
)

trainval_idx, test_idx = None, None

for a, b in test_splitter.split(X, y, groups):
    if contains_all_classes(a) and contains_all_classes(b):
        trainval_idx, test_idx = a, b
        break

if trainval_idx is None:
    raise RuntimeError(
        "Could not make a group-aware test split containing all classes."
    )

val_splitter = GroupShuffleSplit(
    n_splits=2000,
    test_size=0.18,
    random_state=SEED + 1,
)

train_idx, val_idx = None, None

for a, b in val_splitter.split(
    X[trainval_idx], y[trainval_idx], groups[trainval_idx]
):
    real_train = trainval_idx[a]
    real_val = trainval_idx[b]

    if contains_all_classes(real_train) and contains_all_classes(real_val):
        train_idx, val_idx = real_train, real_val
        break

if train_idx is None:
    raise RuntimeError(
        "Could not make a training/validation split with all classes."
    )

def group_set(indices):
    return set(groups[indices])

assert not group_set(train_idx) & group_set(val_idx)
assert not group_set(train_idx) & group_set(test_idx)
assert not group_set(val_idx) & group_set(test_idx)

X_train_raw, X_val_raw, X_test_raw = (
    X[train_idx].copy(),
    X[val_idx].copy(),
    X[test_idx].copy(),
)

y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

def print_split(name, indices):
    print(f"\n{name}: {len(indices)} files, "
          f"{len(group_set(indices))} groups")
    print(Counter(labels[indices]))

print_split("TRAIN", train_idx)
print_split("VALIDATION", val_idx)
print_split("TEST (kept untouched during selection)", test_idx)

# ============================================================
# 4. TRAIN-ONLY NORMALIZATION
# ============================================================

mean = X_train_raw.mean(axis=(0, 1, 2), keepdims=True)
std = X_train_raw.std(axis=(0, 1, 2), keepdims=True)
std = np.maximum(std, 1e-6)

X_train = (X_train_raw - mean) / std
X_val = (X_val_raw - mean) / std
X_test = (X_test_raw - mean) / std

# Save normalization separately for the future Pi deployment.
np.savez(OUT / "mfcc_normalization.npz", mean=mean, std=std)

# ============================================================
# 5. TRAINING-ONLY MFCC AUGMENTATION
# Adds mild noise to MFCC coefficients, not raw audio.
# Validation and test data are never augmented.
# ============================================================

def augment_training(X_input, y_input, copies=4):
    rng = np.random.default_rng(SEED)
    augmented_X = [X_input]
    augmented_y = [y_input]

    for _ in range(copies):
        noise = rng.normal(
            0.0, 0.015, size=X_input.shape
        ).astype(np.float32)

        # Mild global gain variation on MFCC coefficients.
        gain = rng.uniform(
            0.97, 1.03, size=(len(X_input), 1, 1, 1)
        ).astype(np.float32)

        augmented_X.append(X_input * gain + noise)
        augmented_y.append(y_input.copy())

    return (
        np.concatenate(augmented_X, axis=0),
        np.concatenate(augmented_y, axis=0),
    )

# ============================================================
# 6. CNN FACTORY
# Compare a small and two moderate models.
# ============================================================

def build_model(config):
    layers = [
        tf.keras.layers.Input(shape=(N_MFCC, TIME_BINS, 1)),
    ]

    for filters in config["filters"]:
        layers.extend([
            tf.keras.layers.Conv2D(
                filters,
                kernel_size=(3, 3),
                padding="same",
                use_bias=False,
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        ])

    layers.extend([
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(config["dense"], activation="relu"),
        tf.keras.layers.Dropout(config["dropout"]),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax"),
    ])

    model = tf.keras.Sequential(layers)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["lr"]
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

configs = [
    {
        "name": "small",
        "filters": [16, 32],
        "dense": 32,
        "dropout": 0.35,
        "lr": 0.001,
    },
    {
        "name": "medium",
        "filters": [16, 32, 48],
        "dense": 48,
        "dropout": 0.40,
        "lr": 0.0007,
    },
    {
        "name": "regularized",
        "filters": [24, 32],
        "dense": 32,
        "dropout": 0.50,
        "lr": 0.0005,
    },
]

# Balance classes in the original training examples.
class_weight_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)

class_weights = {
    int(k): float(v)
    for k, v in zip(np.unique(y_train), class_weight_array)
}

X_aug, y_aug = augment_training(X_train, y_train, copies=4)

results = []
best_name = None
best_score = -1.0
best_model_path = None

# ============================================================
# 7. COMPARE USING VALIDATION ONLY
# ============================================================

for config in configs:
    print("\n" + "=" * 60)
    print("EXPERIMENT:", config["name"])
    print("=" * 60)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    model = build_model(config)

    run_dir = OUT / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_aug,
        y_aug,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
        shuffle=True,
    )

    # Use best validation-loss checkpoint for fair comparison.
    model = tf.keras.models.load_model(checkpoint)
    val_prob = model.predict(X_val, verbose=0)
    val_pred = np.argmax(val_prob, axis=1)

    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(
        y_val, val_pred, average="macro", zero_division=0
    )

    row = {
        "configuration": config["name"],
        "validation_accuracy": float(val_acc),
        "validation_macro_f1": float(val_f1),
        "epochs_run": len(history.history["loss"]),
        "checkpoint": str(checkpoint),
    }
    results.append(row)

    pd.DataFrame(history.history).to_csv(
        run_dir / "history.csv", index=False
    )

    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Validation macro F1: {val_f1:.4f}")

    # Primary selection metric: macro F1, to avoid optimizing
    # only for the majority class.
    if val_f1 > best_score:
        best_score = val_f1
        best_name = config["name"]
        best_model_path = checkpoint

pd.DataFrame(results).to_csv(
    OUT / "configuration_comparison.csv", index=False
)

print("\n=== CONFIGURATION COMPARISON ===")
print(pd.DataFrame(results).to_string(index=False))
print("\nSelected by validation macro F1:", best_name)

# ============================================================
# 8. FINAL TEST EVALUATION
# Test is evaluated only after selecting the configuration.
# ============================================================

best_model = tf.keras.models.load_model(best_model_path)

test_prob = best_model.predict(X_test, verbose=0)
test_pred = np.argmax(test_prob, axis=1)

test_acc = accuracy_score(y_test, test_pred)
test_f1 = f1_score(
    y_test, test_pred, average="macro", zero_division=0
)

report = classification_report(
    y_test,
    test_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0,
    output_dict=True,
)

matrix = confusion_matrix(
    y_test, test_pred, labels=np.arange(len(encoder.classes_))
)

print("\n" + "=" * 60)
print("FINAL HELD-OUT TEST RESULTS")
print("=" * 60)
print(f"Selected configuration: {best_name}")
print(f"Correct: {(test_pred == y_test).sum()} / {len(y_test)}")
print(f"Test accuracy: {test_acc:.4%}")
print(f"Test macro F1: {test_f1:.4f}")
print("\n", classification_report(
    y_test,
    test_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0,
))
print("Confusion matrix:\n", matrix)

pd.DataFrame(
    matrix,
    index=encoder.classes_,
    columns=encoder.classes_,
).to_csv(OUT / "confusion_matrix.csv")

pd.DataFrame({
    "file": filenames[test_idx],
    "actual": encoder.inverse_transform(y_test),
    "predicted": encoder.inverse_transform(test_pred),
    "correct": test_pred == y_test,
}).to_csv(OUT / "test_predictions.csv", index=False)

with open(OUT / "final_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "selected_configuration": best_name,
        "test_count": int(len(y_test)),
        "test_correct": int((test_pred == y_test).sum()),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "class_order": encoder.classes_.tolist(),
        "classification_report": report,
    }, f, indent=2)

# Save selected Keras model to experiment folder.
keras_path = OUT / "echoripen_model.keras"
best_model.save(keras_path)

with open(OUT / "labels.json", "w", encoding="utf-8") as f:
    json.dump(encoder.classes_.tolist(), f, indent=2)

# Export TFLite, but do NOT copy to the Pi automatically.
converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
tflite_model = converter.convert()

tflite_path = OUT / "echoripen_model.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print("\nEXPERIMENT COMPLETE")
print("Output directory:", OUT)
print("Keras model:", keras_path)
print("TFLite model:", tflite_path)
print("Normalization:", OUT / "mfcc_normalization.npz")
print("Comparison:", OUT / "configuration_comparison.csv")
print("\nExisting deployed model was not overwritten.")
print("Do not deploy until preprocessing compatibility is checked.")
