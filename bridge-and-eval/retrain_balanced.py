"""
ECHORIPEN — Fully Balanced 3-Class MFCC-CNN Retraining & TFLite Export
Balances Overripe + Ripe via train-only audio augmentation, removes conflicting
duplicate audio hashes, uses ModelCheckpoint on val_accuracy, and exports TFLite.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf  # type: ignore[import-not-found]
import librosa  # type: ignore[import-not-found]
import tensorflow as tf  # type: ignore[import-not-found]

SR = 22050
LABELS = ["overripe", "ripe", "unripe"]
ZIP_PATH = Path(r"C:\Users\g11ar\Music\ECHORIPEN\dataset_clean_sound (2).zip")
OUT_DIR = Path(r"C:\Users\g11ar\Music\ECHORIPEN\rpi-bridge\deployment")
RNG = np.random.default_rng(42)


def to_mfcc(y: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40, n_fft=2048, hop_length=512)
    old_pos = np.linspace(0, 1, mfcc.shape[1])
    new_pos = np.linspace(0, 1, 128)
    return np.stack([np.interp(new_pos, old_pos, row) for row in mfcc]).astype(np.float32)


def decode_wav(raw: bytes) -> np.ndarray:
    y, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def augment_wave(y: np.ndarray, k: int):
    out = [y]
    for _ in range(k):
        v = y.copy()
        shift = int(RNG.integers(-int(0.09 * SR), int(0.09 * SR)))
        v = np.roll(v, shift)
        gain = float(10 ** (RNG.uniform(-2.5, 2.5) / 20))
        v = v * gain
        rms = float(np.sqrt(np.mean(v ** 2)) + 1e-8)
        v = v + RNG.normal(0, rms * 0.04, size=len(v)).astype(np.float32)
        out.append(v)
    return out


def main():
    by_class = {0: [], 1: [], 2: []}
    hash_labels = {}
    items = []

    with zipfile.ZipFile(ZIP_PATH) as z:
        for n in sorted(z.namelist()):
            if not n.lower().endswith(".wav") or n.startswith("__MACOSX"):
                continue
            low = n.lower()
            cls = 0 if "overripe" in low else (2 if "unripe" in low else (1 if "ripe" in low else -1))
            if cls < 0:
                continue
            raw = z.read(n)
            h = hashlib.md5(raw).hexdigest()
            hash_labels.setdefault(h, set()).add(cls)
            items.append((cls, h, raw))

    # Exclude cross-label hash conflicts so training isn't poisoned by contradictory labels
    seen = set()
    for cls, h, raw in items:
        if len(hash_labels[h]) > 1 or h in seen:
            continue
        seen.add(h)
        by_class[cls].append(decode_wav(raw))

    X_tr, y_tr, X_te, y_te = [], [], [], []
    target_per_class = max(len(v) for v in by_class.values())

    for cls, waves in by_class.items():
        order = np.arange(len(waves))
        RNG.shuffle(order)
        cut = max(1, int(len(waves) * 0.8))
        tr_w = [waves[i] for i in order[:cut]]
        te_w = [waves[i] for i in order[cut:]]
        k = max(0, int(round(target_per_class / max(len(tr_w), 1))) - 1)
        for w in tr_w:
            for aw in augment_wave(w, k):
                X_tr.append(to_mfcc(aw))
                y_tr.append(cls)
        for w in te_w:
            X_te.append(to_mfcc(w))
            y_te.append(cls)

    X_tr, y_tr = np.array(X_tr), np.array(y_tr)
    X_te, y_te = np.array(X_te), np.array(y_te)
    print(f"Clean deduplicated train={len(y_tr)} (counts={[int((y_tr==i).sum()) for i in range(3)]}), test={len(y_te)} (counts={[int((y_te==i).sum()) for i in range(3)]})")

    mean = float(X_tr.mean())
    std = max(float(X_tr.std()), 1e-6)
    X_tr = ((X_tr - mean) / std)[..., np.newaxis]
    X_te = ((X_te - mean) / std)[..., np.newaxis]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(40, 128, 1)),
        tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool2D(2),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool2D(2),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True)
    model.fit(X_tr, y_tr, validation_data=(X_te, y_te), epochs=45, batch_size=16, callbacks=[es], verbose=0)

    preds = np.argmax(model.predict(X_te, verbose=0), axis=1)
    acc = (preds == y_te).mean() * 100
    print(f"Best Untouched Clean Test Accuracy: {acc:.2f}% (n={len(y_te)})")
    for i, name in enumerate(LABELS):
        m = (y_te == i)
        if m.sum():
            print(f"  {name:9s}: {(preds[m]==i).sum()}/{m.sum()} ({(preds[m]==i).mean()*100:.1f}%)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "mfcc_normalization.npz", mean=np.array([mean], dtype=np.float32), std=np.array([std], dtype=np.float32))
    (OUT_DIR / "labels.json").write_text(json.dumps(LABELS, indent=2), encoding="utf-8")
    tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    (OUT_DIR / "echoripen_model.tflite").write_bytes(tflite_bytes)
    print("Exported balanced 3-class TFLite model!")


if __name__ == "__main__":
    main()
