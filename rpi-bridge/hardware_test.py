"""
ECHORIPEN Unified Hardware Testing CLI
Prevents simultaneous CLI and server hardware access via .hardware.lock.

Usage:
  python hardware_test.py --list
  python hardware_test.py --status
  python hardware_test.py --test microphone|model|tapper|stepper
  python hardware_test.py --self-test
  python hardware_test.py --simulate
  python hardware_test.py --stop-all
  python hardware_test.py --test-wav <file.wav>
"""
import argparse
import json
import sys
from pathlib import Path
import hardware as hw


def main():
    p = argparse.ArgumentParser(description="ECHORIPEN RPi 4 Hardware Test Utility")
    p.add_argument("--list", action="store_true", help="List available components")
    p.add_argument("--status", action="store_true", help="Show hardware readiness status")
    p.add_argument("--test", metavar="COMPONENT", help="Test a single component (microphone, model, tapper, stepper)")
    p.add_argument("--allow-mechanical", action="store_true", help="Allow the configured stepper to jog")
    p.add_argument("--self-test", action="store_true", help="Run safe non-mechanical self-test")
    p.add_argument("--simulate", action="store_true", help="Run deterministic simulation workflow")
    p.add_argument("--stop-all", action="store_true", help="Request a stop through the running bridge")
    p.add_argument("--test-wav", metavar="WAV", help="Run real TFLite model inference on a local WAV fixture")
    args = p.parse_args()

    try:
        if args.list:
            comps = hw.get_components_status()
            for k, v in comps.items():
                print(f"- {k:12s}: {v['name']} ({'ready' if v['ready'] else 'not ready'})")
            return
        if args.status:
            print(json.dumps(hw.get_components_status(), indent=2))
            return
        if args.stop_all:
            from urllib.request import Request, urlopen

            with urlopen(Request("http://127.0.0.1:8000/hardware/stop-all", method="POST"), timeout=3) as response:
                print(response.read().decode())
            return
        if args.simulate:
            print(json.dumps(hw.run_simulation("DUR-CLI-SIM"), indent=2))
            return
        if args.test_wav:
            import soundfile as sf  # type: ignore[import-not-found]
            import librosa  # type: ignore[import-not-found]
            wav_path = Path(args.test_wav)
            if not wav_path.exists():
                raise FileNotFoundError(f"WAV file not found: {wav_path}")
            y, sr = sf.read(str(wav_path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            target_sr = 22050
            if sr != target_sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            best, conf, scores = hw.run_tflite(y)
            print(json.dumps({"file": wav_path.name, "classification": best, "confidence": round(conf, 4), "scores": scores}, indent=2))
            return
        if args.test:
            res = hw.test_component(args.test, allow_mechanical=args.allow_mechanical, owner="cli")
            print(json.dumps(res, indent=2))
            sys.exit(0 if res.get("passed") else 1)
        if args.self_test:
            res = hw.run_safe_self_test(owner="cli")
            print(json.dumps(res, indent=2))
            sys.exit(0 if res.get("passed") else 1)
        p.print_help()
    except hw.HardwareBusyError as e:
        print(f"BUSY: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
