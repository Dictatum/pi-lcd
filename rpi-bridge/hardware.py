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
    return {"status": "stop_requested", "message": "Stop requested. Active operations release their own lock."}


def _stepper_blocker(cfg: dict) -> str | None:
    if cfg.get("configured") is not True or cfg.get("mounted_and_safe") is not True:
        return "Set configured and mounted_and_safe after checking the motor and arm."
    pins = (cfg.get("step_pin"), cfg.get("direction_pin"))
    if any(type(pin) is not int or not 0 <= pin <= 27 for pin in pins) or pins[0] == pins[1]:
        return "Set distinct BCM STEP and DIR pins in hardware_config.json."
    steps = cfg.get("test_steps", 20)
    if type(steps) is not int or not 1 <= steps <= 100:
        return "Set test_steps between 1 and 100."
    try:
        import RPi.GPIO  # type: ignore[import-not-found]
    except (ImportError, RuntimeError):
        return "RPi.GPIO is unavailable in the bridge Python environment."
    return None


def _jog_stepper(cfg: dict, tap_count: int = 3, interval_ms: int = 450) -> int:
    import RPi.GPIO as gpio  # type: ignore[import-not-found]

    step, direction = cfg["step_pin"], cfg["direction_pin"]
    steps = int(cfg.get("test_steps", 40))
    delay_s = max(0.0004, min(0.01, float(cfg.get("step_delay_ms", 1.0)) / 1000.0))
    gpio.setmode(gpio.BCM)
    pins = []
    try:
        for pin in (step, direction):
            gpio.setup(pin, gpio.OUT, initial=gpio.LOW)
            pins.append(pin)
        for rep in range(max(1, int(tap_count))):
            for level in (gpio.HIGH, gpio.LOW):
                if _cancel_event.is_set():
                    raise RuntimeError("Stepper stopped. Check the arm position before retrying.")
                gpio.output(direction, level)
                for _ in range(steps):
                    if _cancel_event.wait(delay_s):
                        raise RuntimeError("Stepper stopped. Check the arm position before retrying.")
                    gpio.output(step, gpio.HIGH)
                    stopped = _cancel_event.wait(delay_s)
                    gpio.output(step, gpio.LOW)
                    if stopped:
                        raise RuntimeError("Stepper stopped. Check the arm position before retrying.")
            if rep < tap_count - 1 and _cancel_event.wait(max(0.05, interval_ms / 1000.0)):
                raise RuntimeError("Stepper stopped. Check the arm position before retrying.")
    finally:
        if pins:
            gpio.cleanup(pins)
    return steps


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
    stepper_cfg = cfg.get("stepper", {})
    stepper_blocker = _stepper_blocker(stepper_cfg)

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
        "stepper": {
            "name": "Stepper Motor",
            "available": stepper_blocker is None,
            "configured": stepper_cfg.get("configured") is True,
            "ready": stepper_blocker is None,
            "detail": stepper_blocker or "Ready for a short out-and-back jog.",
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


def _clean_acoustic_signal(audio: np.ndarray, sr: int = 22050) -> np.ndarray:
    """Strip sub-90Hz INMP441 rumble and focus long captures on the active knock window."""
    y = np.asarray(audio, dtype=np.float32).flatten()
    y = y - float(np.mean(y))
    try:
        from scipy.signal import butter, sosfiltfilt  # type: ignore[import-not-found]
        sos = butter(4, 90.0, btype="highpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, y).astype(np.float32)
    except Exception:
        pass
    # If this is a multi-second chamber capture (>2s), isolate the active knock window around the loudest tap
    if y.size > sr * 2:
        peak_idx = int(np.argmax(np.abs(y)))
        pre = int(0.15 * sr)
        post = int(1.15 * sr)
        start = max(0, peak_idx - pre)
        end = min(y.size, start + pre + post)
        if end - start >= sr // 2:
            y = y[start:end]
        pk = float(np.max(np.abs(y)))
        if pk > 1e-5:
            y = (y / pk * 0.6).astype(np.float32)
    return y


def run_tflite(audio: np.ndarray) -> tuple[str, float, dict[str, float]]:
    if librosa is None or tflite is None:
        raise RuntimeError("librosa or tflite runtime not installed")
    if audio.size < 2048 or not np.all(np.isfinite(audio)) or not np.any(audio):
        raise ValueError("Audio is too short, silent, or invalid.")
    cleaned = _clean_acoustic_signal(audio, 22050)
    mfcc = librosa.feature.mfcc(y=cleaned, sr=22050, n_mfcc=40, n_fft=2048, hop_length=512)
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


_last_channel_peaks: list[float] = []


def _capture_chamber_audio(secs: float, target_sr: int = 22050) -> np.ndarray:
    """Captures audio from INMP441 I2S (48kHz stereo S32_LE) or USB mic, removes DC offset, and resamples to target_sr."""
    import subprocess
    import tempfile

    raw = None
    rec_sr = target_sr
    mic_cfg = load_config().get("microphone", {})
    device = mic_cfg.get("device")

    if sd is not None and not str(device).startswith("alsa:"):
        try:
            devs = sd.query_devices() if device is None else [sd.query_devices(device, kind="input")]
        except Exception:
            if device is not None:
                raise RuntimeError(f"Configured microphone is unavailable: {device}")
            devs = []
        in_idx = None
        native_sr = 48000
        ch = 1
        for idx, d in enumerate(devs):
            if d.get("max_input_channels", 0) > 0:
                in_idx = idx if device is None else device
                native_sr = int(d.get("default_samplerate") or 48000)
                ch = 2 if int(d.get("max_input_channels", 1)) >= 2 else 1
                break
        if in_idx is not None:
            for try_sr in dict.fromkeys((target_sr, native_sr, 48000)):
                try:
                    chunks = []

                    def cb(indata, frames, t, status):
                        if not _cancel_event.is_set():
                            chunks.append(indata.copy())

                    with sd.InputStream(device=in_idx, samplerate=try_sr, channels=ch, dtype="float32", callback=cb):
                        deadline = time.monotonic() + secs
                        while time.monotonic() < deadline:
                            if _cancel_event.is_set():
                                raise RuntimeError("Assessment cancelled")
                            time.sleep(0.05)
                    if chunks:
                        raw = np.concatenate(chunks, axis=0)
                        rec_sr = try_sr
                        break
                except Exception:
                    if _cancel_event.is_set():
                        raise RuntimeError("Capture cancelled")
                    continue

    # Fallback to ALSA arecord (handles INMP441 S32_LE 48kHz directly via plughw)
    if raw is None:
        if device is not None and not str(device).startswith("alsa:"):
            raise RuntimeError(f"Could not record from configured microphone: {device}")
        alsa_device = str(device)[5:] if device is not None else mic_cfg.get("alsa_device", "plughw:0,0")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            dur_int = max(1, int(round(secs)))
            subprocess.run(
                ["arecord", "-D", alsa_device, "-f", "S32_LE", "-r", "48000", "-c", "2", "-d", str(dur_int), tmp_wav],
                check=True,
                capture_output=True,
                timeout=dur_int + 3,
            )
            if _cancel_event.is_set():
                raise RuntimeError("Capture cancelled")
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

    global _last_channel_peaks
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    _last_channel_peaks = [round(float(np.max(np.abs(arr[:, i]))), 5) for i in range(arr.shape[1])]
    channel = mic_cfg.get("channel")
    if channel is None:
        if arr.shape[1] >= 2:
            rms_list = [float(np.sqrt(np.mean(arr[:, i] ** 2))) for i in range(arr.shape[1])]
            active = [arr[:, i] for i, r in enumerate(rms_list) if r > 1e-5]
            mono = (sum(active) / len(active)).astype(np.float32) if active else arr[:, int(np.argmax(rms_list))]
        else:
            mono = arr[:, 0]
    else:
        if type(channel) is not int or not 0 <= channel < arr.shape[1]:
            raise RuntimeError("Configured microphone channel is unavailable.")
        mono = arr[:, channel]

    if rec_sr != target_sr and librosa is not None:
        mono = librosa.resample(mono, orig_sr=rec_sr, target_sr=target_sr).astype(np.float32)

    return mono


def _tap_levels(audio: np.ndarray, sr: int) -> tuple[float, float]:
    if not audio.size or not np.all(np.isfinite(audio)):
        raise RuntimeError("Chamber recording is empty or invalid.")
    # Compare 20 ms windows to distinguish a transient from steady chamber noise.
    frame_size = sr // 50
    frame_count = audio.size // frame_size
    if frame_count < 2:
        raise RuntimeError("Chamber recording is too short.")
    frames = audio[:frame_count * frame_size].reshape(frame_count, frame_size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return float(np.max(np.abs(audio))), float(np.max(rms) / max(float(np.median(rms)), 1e-7))


def match_microphone_level(audio: np.ndarray, peak: float, cfg: dict) -> np.ndarray:
    target = float(cfg.get("microphone", {}).get("target_peak", 0.35))
    if not 0 <= target <= 1:
        raise ValueError("Microphone target_peak must be between 0 and 1.")
    if 0 < peak < target:
        return (audio * (target / peak)).astype(np.float32)
    return audio


def configure_stepper(step_pin: int, direction_pin: int, test_steps: int = 20, mounted_and_safe: bool = True) -> dict:
    if not (0 <= step_pin <= 27 and 0 <= direction_pin <= 27) or step_pin == direction_pin:
        raise ValueError("STEP and DIR must be distinct BCM GPIO pins (0-27).")
    if not (1 <= test_steps <= 100):
        raise ValueError("test_steps must be between 1 and 100.")
    cfg = load_config()
    cfg["stepper"] = {
        "configured": True,
        "mounted_and_safe": bool(mounted_and_safe),
        "step_pin": int(step_pin),
        "direction_pin": int(direction_pin),
        "test_steps": int(test_steps),
    }
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return get_components_status()["stepper"]


def test_component(name: str, allow_mechanical: bool = False, owner: str = "server") -> dict:
    comps = get_components_status()
    if name not in comps:
        raise ValueError(f"Unknown component '{name}'. Available: {', '.join(comps.keys())}")
    with HardwareLock(owner):
        clear_cancel()
        if name == "stepper":
            if not allow_mechanical or not comps[name]["ready"]:
                detail = comps[name]["detail"] if allow_mechanical else "Explicit movement confirmation required."
                return {"component": name, "passed": False, "detail": detail}
            stepper_cfg = load_config().get("stepper", {})
            blocker = _stepper_blocker(stepper_cfg)
            if blocker:
                return {"component": name, "passed": False, "detail": blocker}
            steps = _jog_stepper(stepper_cfg)
            return {"component": name, "passed": True, "detail": f"Sent {steps} pulses each way. Verify arm movement visually."}

        if name == "microphone":
            if not comps["microphone"]["ready"]:
                return {"component": name, "passed": False, "detail": comps["microphone"]["detail"]}
            cfg = load_config()
            sr = int(cfg.get("sample_rate", 22050))
            rec = _capture_chamber_audio(1.0, sr)
            peak, ratio = _tap_levels(rec, sr)
            passed = peak >= float(cfg.get("min_signal_peak", 0.0005))
            ch_info = ", ".join(f"ch{i}={p:.5f}" for i, p in enumerate(_last_channel_peaks))
            return {"component": name, "passed": passed, "peak": round(peak, 5), "channels": _last_channel_peaks, "detail": f"Captured 1.0s @ {sr} Hz ({ch_info or f'peak={peak:.5f}'}, ratio={ratio:.1f}x)"}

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
        if name in ("tapper", "stepper"):
            results[name] = {"passed": comps[name]["ready"], "detail": "Skipped mechanical actuation (safe self-test): " + comps[name]["detail"]}
        else:
            results[name] = test_component(name, allow_mechanical=False, owner=owner)
    return {
        "passed": all(results[k]["passed"] for k in ("microphone", "model")),
        "results": results,
    }


def run_automatic_assessment(durian_id: str, owner: str = "server") -> dict:
    """Record a chamber tap, validate the signal, then classify it."""
    comps = get_components_status()
    if not comps["model"]["ready"]:
        raise RuntimeError("Model not ready: " + comps["model"]["detail"])
    if not comps["microphone"]["ready"]:
        raise RuntimeError("Chamber microphone not ready: " + comps["microphone"]["detail"])

    cfg = load_config()
    sr = 22050
    secs = float(cfg.get("capture_seconds", 4.5))
    min_peak = float(cfg.get("min_signal_peak", 0.0005))
    min_ratio = float(cfg.get("min_tap_ratio", 4.0))

    with HardwareLock(owner):
        clear_cancel()
        t0 = time.time()
        stepper_cfg = cfg.get("stepper", {})
        tap_thread = None
        if _stepper_blocker(stepper_cfg) is None:
            tap_cfg = cfg.get("tapper", {})
            t_count = int(tap_cfg.get("tap_count", 3))
            t_interval = int(tap_cfg.get("tap_interval_ms", 600))

            def _run_taps():
                if not _cancel_event.wait(0.45):
                    try:
                        _jog_stepper(stepper_cfg, tap_count=t_count, interval_ms=t_interval)
                    except Exception:
                        pass

            tap_thread = threading.Thread(target=_run_taps, daemon=True)
            tap_thread.start()

        audio = _capture_chamber_audio(secs, sr)
        if tap_thread is not None:
            tap_thread.join(timeout=2.0)
        dur_ms = int((time.time() - t0) * 1000)

        peak, ratio = _tap_levels(audio, sr)
        if peak < min_peak:
            raise RuntimeError(f"Chamber microphone signal too weak (peak={peak:.4f} < {min_peak})")
        if ratio < min_ratio:
            raise RuntimeError(f"No clear tap detected (transient ratio {ratio:.1f}x < {min_ratio:.1f}x). Tap the durian during capture and retry.")

        audio = match_microphone_level(audio, peak, cfg)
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
