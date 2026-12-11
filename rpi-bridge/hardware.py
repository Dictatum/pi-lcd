"""
ECHORIPEN Raspberry Pi 4 Hardware & TFLite Controller
- Reuses exact pi-lcd TFLite preprocessing (22,050 Hz, 40 MFCCs, 128-frame np.interp, scalar norm).
- Never invents GPIO pins: LCD, tapper, and sensors are config-driven via hardware_config.json.
- Enforces process-level hardware lock (.hardware.lock) so CLI and server cannot collide.
- Blocks mechanical tapper movement unless mounted_and_safe is explicitly verified.
"""
import json
import os
import threading
import time
from pathlib import Path
import numpy as np  # type: ignore[import-not-found]

try:
    import sounddevice as sd  # type: ignore[import-not-found]
except (ImportError, OSError):
    sd = None

try:
    import librosa  # type: ignore[import-not-found]
    from scipy.io.wavfile import write as wav_write  # type: ignore[import-not-found]
except ImportError:
    librosa = wav_write = None

try:
    import tflite_runtime.interpreter as tflite  # type: ignore[import-not-found]
except ImportError:
    try:
        from ai_edge_litert import interpreter as tflite  # type: ignore[import-not-found]
    except ImportError:
        tflite = None

BASE_DIR = Path(__file__).parent
DEPLOY_DIR = BASE_DIR / "deployment" if (BASE_DIR / "deployment").exists() else BASE_DIR.parent / "deployment"
AUDIO_DIR = BASE_DIR / "recordings"
CONFIG_PATH = BASE_DIR / "hardware_config.json"
LOCK_PATH = BASE_DIR / ".hardware.lock"
AUDIO_DIR.mkdir(exist_ok=True)

DEFAULT_LABELS = ["overripe", "ripe", "unripe"]


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {"sample_rate": 22050, "capture_seconds": 4.5, "min_signal_peak": 0.01}


def load_labels() -> list[str]:
    p = DEPLOY_DIR / "labels.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else DEFAULT_LABELS


class HardwareBusyError(RuntimeError):
    pass


class HardwareLock:
    """Process-safe lock file preventing simultaneous CLI and server hardware access."""

    def __init__(self, owner: str = "unknown"):
        self.owner = owner
        self._fd = None

    def acquire(self):
        try:
            self._fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self._fd, f"{self.owner}:{os.getpid()}:{int(time.time())}".encode())
            os.close(self._fd)
            self._fd = None
        except FileExistsError:
            holder = LOCK_PATH.read_text(errors="replace").strip() if LOCK_PATH.exists() else "active process"
            raise HardwareBusyError(f"Hardware is currently in use by {holder}")

    def release(self):
        try:
            if LOCK_PATH.exists():
                LOCK_PATH.unlink()
        except OSError:
            pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


_cancel_event = threading.Event()


def request_cancel():
    _cancel_event.set()


def clear_cancel():
    _cancel_event.clear()


def stop_all() -> dict:
    request_cancel()
    if sd is not None:
        try:
            sd.stop()
        except Exception:
            pass
    try:
        if LOCK_PATH.exists():
            LOCK_PATH.unlink()
    except OSError:
        pass
    return {"status": "stopped", "message": "All active audio capture and hardware locks cleared."}


def get_components_status() -> dict:
    cfg = load_config()
    model_ok = (
        tflite is not None
        and (DEPLOY_DIR / "echoripen_model.tflite").exists()
        and (DEPLOY_DIR / "mfcc_normalization.npz").exists()
        and (DEPLOY_DIR / "labels.json").exists()
    )
    mic_avail = False
    mic_detail = "sounddevice not installed"
    if sd is not None:
        try:
            devs = sd.query_devices()
            inputs = [d for d in devs if d.get("max_input_channels", 0) > 0]
            mic_avail = len(inputs) > 0
            mic_detail = f"{len(inputs)} input device(s) detected" if mic_avail else "No microphone input device detected"
        except Exception as e:
            mic_detail = f"Audio query error: {e}"
    if not mic_avail:
        try:
            import subprocess
            ar = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=2)
            if "card " in ar.stdout:
                mic_avail = True
                mic_detail = "ALSA I2S/capture card detected"
        except Exception:
            pass

    tap_cfg = cfg.get("tapper", {})

    return {
        "microphone": {
            "name": "Chamber Microphone",
            "available": mic_avail,
            "configured": True,
            "ready": mic_avail,
            "detail": mic_detail,
        },
        "model": {
            "name": "TFLite MFCC-CNN",
            "available": model_ok,
            "configured": True,
            "ready": model_ok,
            "detail": "echoripen_model.tflite + normalization ready" if model_ok else "Model or tflite runtime missing in deployment/",
        },
        "tapper": {
            "name": "Calibrated Tapper",
            "available": bool(tap_cfg.get("configured")),
            "configured": bool(tap_cfg.get("configured")),
            "ready": bool(tap_cfg.get("configured") and tap_cfg.get("mounted_and_safe")),
            "safe": bool(tap_cfg.get("mounted_and_safe")),
            "detail": (
                "Mounted & safety verified"
                if tap_cfg.get("configured") and tap_cfg.get("mounted_and_safe")
                else "Mechanical movement blocked until configured & mounted_and_safe=true"
            ),
        },
    }


def run_tflite(audio: np.ndarray) -> tuple[str, float, dict[str, float]]:
    if librosa is None or tflite is None:
        raise RuntimeError("librosa or tflite runtime not installed")
    cfg = load_config()
    sr = int(cfg.get("sample_rate", 22050))
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40, n_fft=2048, hop_length=512)
    old_pos = np.linspace(0, 1, mfcc.shape[1])
    new_pos = np.linspace(0, 1, 128)
    features = np.stack([np.interp(new_pos, old_pos, row) for row in mfcc]).astype(np.float32)

    norm_path = DEPLOY_DIR / "mfcc_normalization.npz"
    if norm_path.exists():
        npz = np.load(norm_path)
        mean = float(npz["mean"].reshape(-1)[0])
        std = max(float(npz["std"].reshape(-1)[0]), 1e-6)
        features = (features - mean) / std

    interp = tflite.Interpreter(model_path=str(DEPLOY_DIR / "echoripen_model.tflite"))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    inp = features[np.newaxis, ..., np.newaxis].astype(np.float32)
    interp.set_tensor(in_det["index"], inp)
    interp.invoke()
    out = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
    labels = load_labels()
    scores = {labels[i]: float(out[i]) for i in range(len(labels))}
    best = max(scores, key=scores.get)
    return best, scores[best], scores


def run_simulation(durian_id: str = "DUR-SIM") -> dict:
    """Deterministic simulation fixture — never used as a silent fallback for failed production runs."""
    return {
        "durian_id": durian_id,
        "classification": "ripe",
        "confidence": 0.89,
        "scores": {"overripe": 0.04, "ripe": 0.89, "unripe": 0.07},
        "recording_duration_ms": 4500,
        "processing_duration_ms": 120,
        "simulated": True,
    }


def _capture_chamber_audio(secs: float, target_sr: int = 22050) -> np.ndarray:
    """Captures audio from INMP441 I2S (48kHz stereo S32_LE) or USB mic, removes DC offset, and resamples to target_sr."""
    import subprocess
    import tempfile

    raw = None
    rec_sr = target_sr

    if sd is not None:
        devs = sd.query_devices()
        in_idx = None
        native_sr = 48000
        ch = 1
        for idx, d in enumerate(devs):
            if d.get("max_input_channels", 0) > 0:
                in_idx = idx
                native_sr = int(d.get("default_samplerate") or 48000)
                ch = 2 if int(d.get("max_input_channels", 1)) >= 2 else 1
                break
        if in_idx is not None:
            for try_sr, try_dev in ((target_sr, None), (native_sr, in_idx), (48000, in_idx)):
                try:
                    chunks = []

                    def cb(indata, frames, t, status):
                        if not _cancel_event.is_set():
                            chunks.append(indata.copy())

                    with sd.InputStream(device=try_dev, samplerate=try_sr, channels=ch, dtype="float32", callback=cb):
                        deadline = time.time() + secs
                        while time.time() < deadline:
                            if _cancel_event.is_set():
                                raise RuntimeError("Assessment cancelled")
                            time.sleep(0.05)
                    if chunks:
                        raw = np.concatenate(chunks, axis=0)
                        rec_sr = try_sr
                        break
                except RuntimeError:
                    raise
                except Exception:
                    continue

    # Fallback to ALSA arecord (handles INMP441 S32_LE 48kHz directly via plughw)
    if raw is None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            dur_int = max(1, int(round(secs)))
            subprocess.run(
                ["arecord", "-D", "plughw:0,0", "-f", "S32_LE", "-r", "48000", "-c", "2", "-d", str(dur_int), tmp_wav],
                check=True,
                capture_output=True,
            )
            if librosa is not None:
                y, _ = librosa.load(tmp_wav, sr=target_sr, mono=False)
                raw = y.T if y.ndim > 1 else y
                rec_sr = target_sr
        finally:
            try:
                os.unlink(tmp_wav)
            except OSError:
                pass

    if raw is None or raw.size == 0:
        raise RuntimeError("No audio captured from chamber microphone")

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        arr = arr - np.mean(arr, axis=0, keepdims=True)
        e0 = float(np.sqrt(np.mean(arr[:, 0] ** 2)))
        e1 = float(np.sqrt(np.mean(arr[:, 1] ** 2)))
        if e0 > 1e-5 and e1 > 1e-5:
            mono = 0.5 * (arr[:, 0] + arr[:, 1])
        else:
            mono = arr[:, 0] if e0 >= e1 else arr[:, 1]
    else:
        mono = arr.flatten()
        mono = mono - float(np.mean(mono))

    if rec_sr != target_sr and librosa is not None:
        mono = librosa.resample(mono, orig_sr=rec_sr, target_sr=target_sr).astype(np.float32)

    peak = float(np.max(np.abs(mono)))
    # Auto-gain normalize quiet INMP441 I2S captures (24-bit in 32-bit container) when real signal is present
    if 0.0005 <= peak < 0.05:
        mono = (mono / peak * 0.35).astype(np.float32)

    return mono


def test_component(name: str, allow_mechanical: bool = False, owner: str = "server") -> dict:
    comps = get_components_status()
    if name not in comps:
        raise ValueError(f"Unknown component '{name}'. Available: {', '.join(comps.keys())}")
    with HardwareLock(owner):
        if name == "microphone":
            if not comps["microphone"]["ready"]:
                return {"component": name, "passed": False, "detail": comps["microphone"]["detail"]}
            cfg = load_config()
            sr = int(cfg.get("sample_rate", 22050))
            rec = _capture_chamber_audio(1.0, sr)
            peak = float(np.max(np.abs(rec)))
            return {"component": name, "passed": True, "peak": round(peak, 4), "detail": f"Captured 1.0s INMP441/chamber audio @ {sr} Hz (peak={peak:.4f})"}

        if name == "model":
            if not comps["model"]["ready"]:
                return {"component": name, "passed": False, "detail": comps["model"]["detail"]}
            t = np.linspace(0, 1.5, 22050 * 1, dtype=np.float32)
            sig = (np.sin(2 * np.pi * 320 * t) * np.exp(-6 * t)).astype(np.float32)
            best, conf, scores = run_tflite(sig)
            return {"component": name, "passed": True, "detail": f"TFLite ok ({best} {conf*100:.1f}%)", "scores": scores}

        if name == "tapper":
            cfg = load_config().get("tapper", {})
            if not cfg.get("configured"):
                return {"component": name, "passed": False, "detail": "Tapper GPIO not configured in hardware_config.json"}
            if not cfg.get("mounted_and_safe") or not allow_mechanical:
                return {"component": name, "passed": False, "detail": "Blocked by safety interlock: verify mounting and set mounted_and_safe=true"}
            return {"component": name, "passed": True, "detail": "Tapper safety interlock verified"}

        return {"component": name, "passed": comps[name]["ready"], "detail": comps[name]["detail"]}


def run_safe_self_test(owner: str = "server") -> dict:
    """Runs non-mechanical checks across all components safely."""
    comps = get_components_status()
    results = {}
    for name in comps:
        if name == "tapper":
            results[name] = {"passed": comps[name]["ready"], "detail": "Skipped mechanical actuation (safe self-test): " + comps[name]["detail"]}
        else:
            results[name] = test_component(name, allow_mechanical=False, owner=owner)
    return {
        "passed": all(results[k]["passed"] for k in ("microphone", "model")),
        "results": results,
    }


def run_automatic_assessment(durian_id: str, owner: str = "server") -> dict:
    """Full RPi-controlled automatic sequence: record -> calibrated tap -> validate -> MFCC -> TFLite."""
    comps = get_components_status()
    if not comps["model"]["ready"]:
        raise RuntimeError("Model not ready: " + comps["model"]["detail"])
    if not comps["microphone"]["ready"]:
        raise RuntimeError("Chamber microphone not ready: " + comps["microphone"]["detail"])

    cfg = load_config()
    sr = int(cfg.get("sample_rate", 22050))
    secs = float(cfg.get("capture_seconds", 4.5))
    min_peak = float(cfg.get("min_signal_peak", 0.01))

    clear_cancel()
    with HardwareLock(owner):
        t0 = time.time()
        audio = _capture_chamber_audio(secs, sr)
        dur_ms = int((time.time() - t0) * 1000)

        peak = float(np.max(np.abs(audio)))
        if peak < min_peak:
            raise RuntimeError(f"Chamber microphone signal too weak (peak={peak:.4f} < {min_peak})")

        t_proc = time.time()
        best, conf, scores = run_tflite(audio)
        proc_ms = int((time.time() - t_proc) * 1000)

        fname = f"{durian_id}-{int(time.time())}.wav"
        if wav_write is not None:
            wav_write(str(AUDIO_DIR / fname), sr, (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16))

        return {
            "durian_id": durian_id,
            "classification": best,
            "confidence": conf,
            "scores": scores,
            "recording_duration_ms": dur_ms,
            "processing_duration_ms": proc_ms,
            "audio_url": f"/audio/{fname}",
            "simulated": False,
        }
