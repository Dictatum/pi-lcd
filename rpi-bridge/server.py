"""
ECHORIPEN Raspberry Pi 4 Local Wi-Fi Server (Automatic Assessment + Hardware Diagnostics)
Run:
  python -m uvicorn server:app --host 0.0.0.0 --port 8000
"""
import atexit
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException  # type: ignore[import-not-found]
from fastapi.middleware.cors import CORSMiddleware  # type: ignore[import-not-found]
from fastapi.responses import FileResponse  # type: ignore[import-not-found]
import hardware as hw


@asynccontextmanager
async def lifespan(app: FastAPI):
    hw.preload_model()
    yield
    hw.stop_all()


atexit.register(hw.stop_all)

app = FastAPI(title="ECHORIPEN RPi 4 Bridge", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Re-export for existing tests
SR = int(hw.load_config().get("sample_rate", 22050))
run_tflite = hw.run_tflite


@app.get("/health")
def health():
    comps = hw.get_components_status()
    model_ready = comps["model"]["ready"]
    mic_ready = comps["microphone"]["ready"]
    hw_ready = model_ready and mic_ready
    return {
        "status": "ok" if hw_ready else "degraded",
        "device": "raspberry-pi-4",
        "mode": "production",
        "busy": hw.LOCK_PATH.exists(),
        "hardware_ready": hw_ready,
        "model_ready": model_ready,
        "mic_ready": mic_ready,
        "sample_rate": SR,
        "components": comps,
        "error": None if hw_ready else "One or more core hardware components are not ready",
    }


@app.get("/hardware/status")
def hardware_status():
    return health()


@app.post("/assess/auto")
def assess_auto(payload: dict):
    durian_id = payload.get("durian_id", "DUR-0000")
    mode = payload.get("mode", "production")
    if mode == "simulation":
        return hw.run_simulation(durian_id)
    try:
        return hw.run_automatic_assessment(durian_id, owner="server")
    except hw.HardwareBusyError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/assess/cancel")
def assess_cancel():
    hw.request_cancel()
    return {"status": "cancelling"}


@app.post("/hardware/stepper/config")
def stepper_config(payload: dict):
    try:
        return hw.configure_stepper(
            step_pin=int(payload["step_pin"]),
            direction_pin=int(payload["direction_pin"]),
            test_steps=int(payload.get("test_steps", 40)),
            mounted_and_safe=bool(payload.get("mounted_and_safe", True)),
            step_delay_us=float(payload.get("step_delay_us", 900.0)),
            start_delay_us=float(payload["start_delay_us"]) if payload.get("start_delay_us") is not None else None,
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/hardware/test/{component}")
def test_component(component: str, payload: dict | None = None):
    allow_mech = (payload or {}).get("allow_mechanical") is True
    try:
        return hw.test_component(component, allow_mechanical=allow_mech, owner="server")
    except hw.HardwareBusyError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/hardware/self-test")
def self_test():
    try:
        return hw.run_safe_self_test(owner="server")
    except hw.HardwareBusyError as e:
        raise HTTPException(409, str(e))


@app.post("/hardware/stop-all")
def stop_all():
    return hw.stop_all()


@app.get("/audio/{filename}")
def get_audio(filename: str):
    path = hw.AUDIO_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Audio file not found")
    return FileResponse(str(path), media_type="audio/wav")
