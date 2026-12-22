#!/usr/bin/env bash
set -euo pipefail

# Deploy unhold to a remote VPS host (/opt/unhold).
# Usage: ./deploy/deploy.sh [ssh-host]

TARGET_HOST="${1:-your-vps}"
REMOTE_DIR="/opt/unhold"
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
if ! id -u unhold >/dev/null 2>&1; then
  useradd --system --home-dir /var/lib/unhold --create-home --shell /usr/sbin/nologin unhold
fi

mkdir -p /var/lib/unhold/recordings
chmod 700 /var/lib/unhold/recordings
chown -R unhold:unhold /var/lib/unhold
chown -R unhold:unhold /opt/unhold
if [ -f /opt/unhold/.env ]; then
  chmod 600 /opt/unhold/.env
  chown unhold:unhold /opt/unhold/.env
fi

cp /opt/unhold/deploy/systemd/unhold.service /etc/systemd/system/unhold.service
systemctl daemon-reload
systemctl enable unhold

if [ -d /etc/httpd/conf.d ]; then
  cp /opt/unhold/deploy/apache/unhold.conf /etc/httpd/conf.d/unhold-proxy.inc
  echo "Copied Apache snippet to /etc/httpd/conf.d/unhold-proxy.inc (include inside your SSL vhost)."
fi

systemctl restart unhold
if command -v apachectl >/dev/null 2>&1 && apachectl configtest >/dev/null 2>&1; then
  systemctl reload httpd || true
fi

sleep 6
curl -fsS http://127.0.0.1:8765/health
echo ""
EOF

echo "==> Deployment complete."
