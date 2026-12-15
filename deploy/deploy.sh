#!/usr/bin/env bash
set -euo pipefail

# Deploy service-seeker to a remote VPS host (/opt/service-seeker).
# Usage: ./deploy/deploy.sh [ssh-host]

TARGET_HOST="${1:-your-vps}"
REMOTE_DIR="/opt/service-seeker"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "==> Syncing repository to ${TARGET_HOST}:${REMOTE_DIR}..."
ssh "${TARGET_HOST}" "mkdir -p ${REMOTE_DIR}"
rsync -avz --delete \
  --exclude '.venv/' \
  --exclude '.env' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude 'smart_turn_audio_log/' \
  --exclude 'recordings/' \
  "${REPO_ROOT}/" "${TARGET_HOST}:${REMOTE_DIR}/"

echo "==> Installing Python dependencies with uv..."
ssh "${TARGET_HOST}" "cd ${REMOTE_DIR} && /root/.local/bin/uv sync --frozen"

echo "==> Installing systemd unit and Apache reverse proxy config..."
ssh "${TARGET_HOST}" bash -s <<'EOF'
set -euo pipefail
if ! id -u service-seeker >/dev/null 2>&1; then
  useradd --system --home-dir /var/lib/service-seeker --create-home --shell /usr/sbin/nologin service-seeker
fi

mkdir -p /var/lib/service-seeker/recordings
chmod 700 /var/lib/service-seeker/recordings
chown -R service-seeker:service-seeker /var/lib/service-seeker
chown -R service-seeker:service-seeker /opt/service-seeker
if [ -f /opt/service-seeker/.env ]; then
  chmod 600 /opt/service-seeker/.env
  chown service-seeker:service-seeker /opt/service-seeker/.env
fi

cp /opt/service-seeker/deploy/systemd/service-seeker.service /etc/systemd/system/service-seeker.service
systemctl daemon-reload
systemctl enable service-seeker

if [ -d /etc/httpd/conf.d ]; then
  cp /opt/service-seeker/deploy/apache/service-seeker.conf /etc/httpd/conf.d/service-seeker-proxy.inc
  echo "Copied Apache snippet to /etc/httpd/conf.d/service-seeker-proxy.inc (include inside your SSL vhost)."
fi

systemctl restart service-seeker
if command -v apachectl >/dev/null 2>&1 && apachectl configtest >/dev/null 2>&1; then
  systemctl reload httpd || true
fi

sleep 6
curl -fsS http://127.0.0.1:8765/health
echo ""
EOF

echo "==> Deployment complete."
