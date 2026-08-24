#!/usr/bin/env bash
# Bare-metal install helper for running Cortex VM Analyzer via systemd,
# as an alternative to Docker/Compose. Assumes a Debian/Ubuntu-style host
# with Python 3.11+ available.
#
# Usage (run from the repo root):
#   sudo ./deploy/install.sh
#
# This installs the app to /opt/cortex-vm-analyzer under a dedicated
# unprivileged "app" user, creates a venv, installs dependencies, and
# registers + starts the systemd service. Adjust paths/user as needed for
# your environment.

set -euo pipefail

APP_DIR="/opt/cortex-vm-analyzer"
APP_USER="app"

if [ "$(id -u)" -ne 0 ]; then
  echo "This script must be run as root (it writes to /opt and /etc/systemd)." >&2
  exit 1
fi

if ! id -u "$APP_USER" >/dev/null 2>&1; then
  echo "Creating unprivileged user '$APP_USER'..."
  useradd --system --create-home --shell /usr/sbin/nologin "$APP_USER"
fi

echo "Copying application files to $APP_DIR..."
mkdir -p "$APP_DIR"
rsync -a --exclude ".git" --exclude ".venv" --exclude ".cache" --exclude ".data" ./ "$APP_DIR"/
chown -R "$APP_USER":"$APP_USER" "$APP_DIR"

echo "Creating virtualenv and installing dependencies..."
sudo -u "$APP_USER" python3 -m venv "$APP_DIR/.venv"
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"

if [ ! -f "$APP_DIR/.env" ]; then
  echo "No .env found -- copying .env.example. Edit $APP_DIR/.env to add an OpenAI key (optional)."
  sudo -u "$APP_USER" cp "$APP_DIR/.env.example" "$APP_DIR/.env"
fi

echo "Installing systemd unit..."
cp "$APP_DIR/deploy/cortex-vm-analyzer.service" /etc/systemd/system/cortex-vm-analyzer.service
systemctl daemon-reload
systemctl enable --now cortex-vm-analyzer

echo "Done. Check status with: systemctl status cortex-vm-analyzer"
echo "App should be reachable at http://<this-host>:8501"
