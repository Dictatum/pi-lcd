"""
ECHORIPEN — Overripe Audio Data Augmentation (Train-Only, Leakage-Free)
Extracts real overripe .wav files from dataset_clean_sound (2).zip,
performs an 80/20 Train/Test split FIRST, and augments ONLY the Training split.
"""
import io
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf  # type: ignore[import-not-found]
import librosa  # type: ignore[import-not-found]

SR = 22050
ZIP_PATH = Path(r"C:\Users\g11ar\Music\ECHORIPEN\dataset_clean_sound (2).zip")
OUT_DIR = Path(r"C:\Users\g11ar\Music\ECHORIPEN\augmented_overripe")
TRAIN_DIR = OUT_DIR / "train"
TEST_DIR = OUT_DIR / "test"
RNG = np.random.default_rng(42)


def save_wav(path: Path, y: np.ndarray):
    y = np.clip(y, -1.0, 1.0).astype(np.float32)
    sf.write(str(path), y, SR, subtype="PCM_16")


def augment_variants(y: np.ndarray):
    variants = []
    # 1. Time shift (+/- 100ms) + slight gain
    shift = int(RNG.integers(-int(0.1 * SR), int(0.1 * SR)))
    gain = float(10 ** (RNG.uniform(-2.5, 2.5) / 20))
    variants.append(("shift", np.roll(y, shift) * gain))

    # 2. Subtle time stretch (0.96x - 1.04x)
    rate = float(RNG.uniform(0.96, 1.04))
    variants.append(("stretch", librosa.effects.time_stretch(y, rate=rate)))

    # 3. Micro pitch shift (+/- 0.5 semitones)
    steps = float(RNG.choice([-0.5, -0.35, 0.35, 0.5]))
    variants.append(("pitch", librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)))

    # 4. Low-level ambient noise (SNR ~25 dB) + time shift
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-8)
    noise = RNG.normal(0, rms * 0.055, size=len(y)).astype(np.float32)
    shift2 = int(RNG.integers(-int(0.08 * SR), int(0.08 * SR)))
    variants.append(("noise", np.roll(y + noise, shift2)))

    return variants


def main():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH) as z:
        files = sorted(
            n for n in z.namelist()
            if n.lower().endswith(".wav") and "overripe" in n.lower() and not n.startswith("__MACOSX")
        )
        n_total = len(files)
        idx = np.arange(n_total)
        RNG.shuffle(idx)
        split = int(n_total * 0.8)
        train_files = [files[i] for i in idx[:split]]
        test_files = [files[i] for i in idx[split:]]

        for name in test_files:
            y, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            save_wav(TEST_DIR / Path(name).name, y)

        aug_count = 0
        for name in train_files:
            y, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            stem = Path(name).stem
            save_wav(TRAIN_DIR / f"{stem}_orig.wav", y)
            for tag, aug in augment_variants(y):
                save_wav(TRAIN_DIR / f"{stem}_aug_{tag}.wav", aug)
                aug_count += 1

    print(f"Real Overripe total : {n_total}")
    print(f"Test set (untouched): {len(test_files)} -> {TEST_DIR}")
    print(f"Train real          : {len(train_files)}")
    print(f"Train augmented     : {aug_count}")
    print(f"Train TOTAL         : {len(train_files) + aug_count} -> {TRAIN_DIR}")


if __name__ == "__main__":
    main()
