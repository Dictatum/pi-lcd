#!/usr/bin/env bash
# ECHORIPEN One-Time Raspberry Pi 4 Installer + Systemd Auto-Start
# Preserves existing LCD and hardware services.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$APP_DIR/.venv"
SERVICE_NAME="echoripen-bridge.service"

echo "[1/4] Installing system audio library & Python virtual environment..."
sudo apt-get update -y && sudo apt-get install -y libportaudio2
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install fastapi uvicorn sounddevice librosa numpy scipy RPi.GPIO
"$VENV_DIR/bin/pip" install ai-edge-litert || "$VENV_DIR/bin/pip" install tflite-runtime

echo "[2/4] Validating model artifacts..."
DEPLOY_DIR="$APP_DIR/deployment"
if [ ! -d "$DEPLOY_DIR" ] && [ -d "$APP_DIR/../deployment" ]; then
  DEPLOY_DIR="$(cd "$APP_DIR/../deployment" && pwd)"
fi
for f in echoripen_model.tflite mfcc_normalization.npz labels.json; do
  if [ ! -f "$DEPLOY_DIR/$f" ]; then
    echo "ERROR: Missing $DEPLOY_DIR/$f"
    exit 1
  fi
done
echo "Found model artifacts in $DEPLOY_DIR"

echo "[3/4] Running safe non-mechanical self-test..."
"$VENV_DIR/bin/python" "$APP_DIR/hardware_test.py" --status

echo "[4/4] Installing systemd service ($SERVICE_NAME)..."
sudo tee "/etc/systemd/system/$SERVICE_NAME" > /dev/null <<EOF
[Unit]
Description=ECHORIPEN Raspberry Pi 4 Acoustic Bridge
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
ExecStart=$VENV_DIR/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"
sudo systemctl restart "$SERVICE_NAME"
sudo systemctl status "$SERVICE_NAME" --no-pager
echo "ECHORIPEN bridge installed and running on port 8000."
