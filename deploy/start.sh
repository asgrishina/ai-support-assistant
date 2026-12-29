#!/bin/sh
# Start the complete system: model server, database, search index, service and monitoring. The README shows how to stop it.
set -eu
cd "$(dirname "$0")/.."
wait_for() { curl -sf -o /dev/null --retry 60 --retry-delay 1 --retry-connrefused "$1"; }

# systemd starts the model server again after a failure, and stops it before it can fill the memory of the computer.
systemctl --user is-active -q support-models || systemd-run --user -q --collect --unit=support-models \
  -p Restart=always -p RestartSec=1 -p MemoryMax=3G -p MemorySwapMax=0 --setenv=SLOTS="${SLOTS:-2}" sh "$PWD/deploy/models.sh"
wait_for http://127.0.0.1:11500/api/version
docker compose up -d qdrant
wait_for http://127.0.0.1:6333/readyz
OLLAMA_URL=http://127.0.0.1:11500 uv run python -m support_assistant.rag  # takes about 25 minutes, but only the first time
docker compose up -d --build --wait
echo "Ready: http://localhost:8080 (customers), http://localhost:3001 (dashboard)"
