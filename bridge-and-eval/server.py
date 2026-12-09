"""
ECHORIPEN Raspberry Pi 4 Local Wi-Fi Bridge (Chamber Mic + On-Pi TFLite)
Place next to Dictatum/pi-lcd deployment/ folder on the Raspberry Pi 4:
  pip install fastapi uvicorn sounddevice librosa numpy scipy tflite-runtime
  uvicorn server:app --host 0.0.0.0 --port 8000
"""
import json, time, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException  # type: ignore[import-not-found]
from fastapi.middleware.cors import CORSMiddleware  # type: ignore[import-not-found]
from fastapi.responses import FileResponse  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]

try:
    import sounddevice as sd  # type: ignore[import-not-found]
    import librosa  # type: ignore[import-not-found]
    from scipy.io.wavfile import write as wav_write  # type: ignore[import-not-found]
except ImportError:
    sd = librosa = wav_write = None

try:
    import tflite_runtime.interpreter as tflite  # type: ignore[import-not-found]
except ImportError:
    try:
        from ai_edge_litert import interpreter as tflite  # type: ignore[import-not-found]
    except ImportError:
        tflite = None

app = FastAPI(title="ECHORIPEN RPi 4 Bridge")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

SR = 22050
DEPLOY_DIR = Path(__file__).parent / "deployment"
AUDIO_DIR = Path(__file__).parent / "recordings"
AUDIO_DIR.mkdir(exist_ok=True)

LABELS = ["overripe", "ripe", "unripe"]
if (DEPLOY_DIR / "labels.json").exists():
    LABELS = json.loads((DEPLOY_DIR / "labels.json").read_text())

state = {"recording": False, "chunks": [], "stream": None, "t0": 0.0, "durian_id": ""}
lock = threading.Lock()

def run_tflite(audio: np.ndarray):
    mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=40, n_fft=2048, hop_length=512)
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
    scores = {LABELS[i]: float(out[i]) for i in range(len(LABELS))}
    best = max(scores, key=scores.get)
    return best, scores[best], scores

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": "raspberry-pi-4",
        "mic_source": "rpi-chamber-mic",
        "model_ready": (DEPLOY_DIR / "echoripen_model.tflite").exists(),
        "sample_rate": SR,
    }

@app.post("/record/start")
def record_start(payload: dict):
    if sd is None:
        raise HTTPException(500, "sounddevice not installed on RPi 4")
    with lock:
        if state["stream"] is not None:
            state["stream"].stop()
            state["stream"].close()
        state["chunks"] = []
        state["durian_id"] = payload.get("durian_id", "DUR-0000")
        state["t0"] = time.time()
        state["recording"] = True

        def cb(indata, frames, t, status):
            if state["recording"]:
                state["chunks"].append(indata.copy())

        state["stream"] = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb)
        state["stream"].start()
    return {"status": "recording", "durian_id": state["durian_id"]}

@app.post("/record/cancel")
def record_cancel():
    with lock:
        state["recording"] = False
        if state["stream"] is not None:
            state["stream"].stop()
            state["stream"].close()
            state["stream"] = None
        state["chunks"] = []
    return {"status": "cancelled"}

@app.post("/record/stop")
def record_stop(payload: dict):
    t_proc = time.time()
    with lock:
        state["recording"] = False
        if state["stream"] is not None:
            state["stream"].stop()
            state["stream"].close()
            state["stream"] = None
        dur_ms = int((time.time() - state["t0"]) * 1000)
        chunks = state["chunks"]
        durian_id = payload.get("durian_id") or state["durian_id"] or "DUR-0000"
        state["chunks"] = []

    if not chunks or dur_ms < 800:
        raise HTTPException(400, "Recording is too short or no chamber audio captured")

    audio = np.concatenate(chunks, axis=0).flatten()
    if float(np.max(np.abs(audio))) < 0.01:
        raise HTTPException(400, "Chamber microphone signal is too weak")

    fname = f"{durian_id}-{int(time.time())}.wav"
    if wav_write is not None:
        wav_write(str(AUDIO_DIR / fname), SR, (audio * 32767).astype(np.int16))

    if tflite is None or not (DEPLOY_DIR / "echoripen_model.tflite").exists():
        raise HTTPException(500, "echoripen_model.tflite or tflite-runtime missing on RPi 4")

    best, conf, scores = run_tflite(audio)
    return {
        "durian_id": durian_id,
        "classification": best,
        "confidence": conf,
        "scores": scores,
        "recording_duration_ms": dur_ms,
        "processing_duration_ms": int((time.time() - t_proc) * 1000),
        "audio_url": f"/audio/{fname}",
    }

@app.get("/audio/{filename}")
def get_audio(filename: str):
    path = AUDIO_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Audio file not found")
    return FileResponse(str(path), media_type="audio/wav")
