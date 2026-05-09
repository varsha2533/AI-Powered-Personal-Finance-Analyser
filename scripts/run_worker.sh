#!/usr/bin/env bash
set -euo pipefail

# Resolve project root (one level up from this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR%/scripts}"
cd "$PROJECT_ROOT"

# Load .env if present (export all variables)
if [[ -f .env ]]; then
  echo "[run_worker] Loading environment from .env"
  # shellcheck disable=SC1091
  set -a
  source .env
  set +a
fi

# macOS fork safety for RQ worker processes
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
echo "[run_worker] Set OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES for macOS fork safety"

# Default REDIS_URL if not provided
: "${REDIS_URL:=redis://localhost:6379/0}"
export REDIS_URL

echo "[run_worker] Using REDIS_URL=$REDIS_URL"

# Activate virtual environment if available
if [[ -f venv/bin/activate ]]; then
  echo "[run_worker] Activating virtualenv at venv/"
  # shellcheck disable=SC1091
  source venv/bin/activate
else
  echo "[run_worker] No venv found at venv/. Proceeding with system Python."
fi

# Basic preflight: show Python and package versions
PY_VER=$(python -c 'import sys; print(".".join(map(str, sys.version_info[:3])))') || PY_VER="unknown"
echo "[run_worker] Python version: $PY_VER"
python -c 'import rq, redis; print(f"rq={rq.__version__}, redis={redis.__version__}")' || echo "[run_worker] rq/redis not importable yet"

# Start the RQ worker via our Python bootstrap
QUEUE_NAME="scoring"
echo "[run_worker] Starting RQ worker for queue: $QUEUE_NAME"
exec python -m app.tasks.worker
