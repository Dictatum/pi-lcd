#!/usr/bin/env bash
set -euo pipefail

CFG="/boot/firmware/config.txt"
if [ ! -f "$CFG" ] && [ -f "/boot/config.txt" ]; then
  CFG="/boot/config.txt"
fi

if ! grep -q "^dtparam=i2s=on" "$CFG"; then
  echo "dtparam=i2s=on" | sudo tee -a "$CFG" > /dev/null
fi

if ! grep -q "^dtoverlay=googlevoicehat-soundcard" "$CFG"; then
  echo "dtoverlay=googlevoicehat-soundcard" | sudo tee -a "$CFG" > /dev/null
fi

sudo systemctl restart echoripen-bridge.service || true

echo "========================================================"
echo "INMP441 I2S microphone driver enabled in $CFG!"
echo "1. Switch Wi-Fi BACK to Hotspot (echoripenRPI)"
echo "2. Run: sudo reboot"
echo "========================================================"
