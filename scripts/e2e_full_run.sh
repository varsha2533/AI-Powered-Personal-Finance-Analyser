#!/usr/bin/env bash
# Full end-to-end run: anomaly -> SHAP/LIME -> Gemini NLP
# Copy-paste this block and run from ANY location (it will cd into PROJECT_ROOT)
set -euo pipefail

PROJECT_ROOT="/Users/varshaaa25/Major_Project/AI_Personal_Finance_Analyser"
VENV="$PROJECT_ROOT/venv311"
PY="$VENV/bin/python"
ACTIVATE="$VENV/bin/activate"
export PYTHONPATH="$PROJECT_ROOT"

cd "$PROJECT_ROOT"

# Load .env if present
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

# Quick preflight
echo "### Preflight"
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "VENV=$VENV"
echo "PYTHON=$PY"
if [[ -n "${GOOGLE_API_KEY:-}" ]]; then echo "GOOGLE_API_KEY set? -> YES"; else echo "GOOGLE_API_KEY set? -> NO (Gemini fallback to template)"; fi

# Activate venv (if available)
if [[ -f "$ACTIVATE" ]]; then
  # shellcheck disable=SC1090
  source "$ACTIVATE"
fi

# Check jq installed
if ! command -v jq >/dev/null 2>&1; then
  echo "ERROR: jq is required for JSON parsing. Install it (brew install jq) and re-run."
  exit 1
fi

# Log files
UVICORN_LOG="/tmp/uvicorn_windsurf.log"
WORKER_LOG="/tmp/worker_windsurf.log"
SMOKE_OUT="/tmp/windsurf_smoke.out"
DB_INSPECT="/tmp/windsurf_db_inspect.out"

# Decide port to avoid conflicts (default 8001)
PORT=${PORT:-8001}
HOST=${HOST:-127.0.0.1}

# Start uvicorn (background)
echo "### Starting uvicorn on $HOST:$PORT..."
pkill -f "uvicorn .*app.main:app" || true
nohup "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT" --reload > "$UVICORN_LOG" 2>&1 &
sleep 2
echo "uvicorn logs (tail):"
tail -n 40 "$UVICORN_LOG" || true

BASE_URL="http://$HOST:$PORT"

# Check Redis reachability; if not reachable, skip worker
REDIS_URL_CHECK="${REDIS_URL:-redis://localhost:6379/0}"
WORKER_STARTED=0

can_reach_redis() {
  "$PY" - "$REDIS_URL_CHECK" <<'PY'
import sys
url = sys.argv[1]
try:
    from redis import Redis
except Exception:
    print("NO_REDIS_LIB")
    sys.exit(2)
try:
    r = Redis.from_url(url)
    ok = r.ping()
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
except Exception as e:
    print("FAIL")
    sys.exit(1)
PY
}

REDIS_STATUS=$(can_reach_redis || true)
if [[ "$REDIS_STATUS" == "OK" ]]; then
  echo "### Redis reachable at $REDIS_URL_CHECK — starting RQ worker..."
  pkill -f "app.tasks.worker" || true
  export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
  nohup "$PY" -m app.tasks.worker > "$WORKER_LOG" 2>&1 &
  WORKER_STARTED=1
  sleep 2
  echo "worker logs (tail):"
  tail -n 80 "$WORKER_LOG" || true
else
  echo "### Redis not reachable or redis-py missing; skipping worker start. Status=$REDIS_STATUS" | tee "$WORKER_LOG"
fi

# 0) Create/register a test user and login
UNAME="itest_$(date +%s)"
PASS="P@ssw0rd123!"
echo "### Registering test user: $UNAME"
REG_RESP=$(curl -sS -X POST "$BASE_URL/auth/register" \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"$UNAME\",\"email\":\"$UNAME@example.com\",\"password\":\"$PASS\"}" || true)
echo "register response: $(echo "$REG_RESP" | jq -S . || echo "$REG_RESP")"

echo "### Logging in to get token"
TOKEN=$(curl -sS -X POST "$BASE_URL/auth/login" \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"$UNAME\",\"password\":\"$PASS\"}" | jq -r .access_token) || true

if [[ -z "${TOKEN:-}" || "$TOKEN" == "null" ]]; then
  echo "ERROR: login failed; token missing. See $UVICORN_LOG"
  tail -n 80 "$UVICORN_LOG"
  exit 2
fi
echo "Got token (length ${#TOKEN})"

# 1) Get current user info (to obtain user_id if endpoints expect it)
ME_JSON=$(curl -sS -X GET "$BASE_URL/auth/me" -H "Authorization: Bearer $TOKEN")
USER_ID=$(echo "$ME_JSON" | jq -r '.id // empty')
echo "Current user id -> $USER_ID"

# 2) Create a transaction
echo "### Creating a transaction (amount 5000, category Dining)"
TX_CREATE=$(curl -sS -X POST "$BASE_URL/transactions" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d "$(jq -n --arg uid "$USER_ID" --argjson amt 5000 --arg cat "Dining" '{user_id:(($uid|tonumber)? // null), amount:$amt, category:$cat}')" || true)

echo "transaction create response: $(echo "$TX_CREATE" | jq -S . || echo "$TX_CREATE")"

# Determine tx id
TX_ID=$(echo "$TX_CREATE" | jq -r '.id // .detail // empty' 2>/dev/null || true)
if [[ "$TX_ID" == "null" || -z "$TX_ID" ]]; then
  # try listing latest transaction
  TX_ID=$(curl -sS -X GET "$BASE_URL/transactions" -H "Authorization: Bearer $TOKEN" | jq '.[0].id' 2>/dev/null || true)
fi
if [[ -z "$TX_ID" || "$TX_ID" == "null" ]]; then
  echo "ERROR: couldn't determine transaction id. Dumping server log tail:"
  tail -n 200 "$UVICORN_LOG"
  exit 3
fi
echo "Transaction id: $TX_ID"

# 3) Immediate model predict (no DB write)
echo "### Calling /ml/predict for immediate decision"
PRED_RESP=$(curl -sS -X POST "$BASE_URL/ml/predict" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d "{\"user_id\":$USER_ID,\"amount\":5000,\"category\":\"Dining\",\"timestamp\":\"$(date -u +"%Y-%m-%dT%H:%M:%SZ")\"}" || true)
echo "predict response: $(echo "$PRED_RESP" | jq -S . || echo "$PRED_RESP")"

# 4) Trigger SHAP local and LIME explain (these will persist explanation rows)
echo "### Triggering SHAP local explanation for tx $TX_ID"
curl -sS -X GET "$BASE_URL/explainability/local-explanation/$TX_ID" -H "Authorization: Bearer $TOKEN" -o /tmp/local_explain.json || true
echo "local-explanation output (trim):"
jq -S . /tmp/local_explain.json || cat /tmp/local_explain.json || true

echo "### Triggering LIME explanation for tx $TX_ID (may be heavier)"
curl -sS -X GET "$BASE_URL/explainability/lime-explanation/$TX_ID?num_features=8&num_samples=2000" -H "Authorization: Bearer $TOKEN" -o /tmp/lime_explain.json || true
echo "lime-explanation output (trim):"
jq -S . /tmp/lime_explain.json || cat /tmp/lime_explain.json || true

# 5) Optionally ask the server to generate Gemini NLP explanation (requires GOOGLE_API_KEY)
echo "### Triggering /ml/explain to produce NL explanation (Gemini). This will fallback to template if key absent."
EXPLAIN_RESP=$(curl -sS -X POST "$BASE_URL/ml/explain" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d "{\"transaction_id\": $TX_ID, \"model_type\": \"SHAP\"}" || true)
echo "ml/explain response: $(echo "$EXPLAIN_RESP" | jq -S . || echo "$EXPLAIN_RESP")"

# 6) Poll stored explanations until present (timeout ~60s)
echo "### Polling stored explanations for tx $TX_ID (up to 60s)"
FOUND=0
for i in {1..30}; do
  sleep 2
  SJSON=$(curl -sS -X GET "$BASE_URL/explainability/stored-explanations/$TX_ID" -H "Authorization: Bearer $TOKEN" || true)
  # check if there is at least one explanation object in array
  if echo "$SJSON" | jq -e '(.explanations // []) | (type=="array") and (length > 0)' >/dev/null 2>&1; then
    echo "Found explanations at attempt $i:"
    echo "$SJSON" | jq -S .
    FOUND=1
    break
  fi
  echo -n "."
done
echo

if [[ "$FOUND" -ne 1 ]]; then
  echo "WARNING: Stored explanations did not appear within timeout. Check $WORKER_LOG and $UVICORN_LOG"
  tail -n 200 "$WORKER_LOG" || true
  tail -n 200 "$UVICORN_LOG" || true
else
  echo "SUCCESS: Explanation persisted for tx $TX_ID"
fi

# 7) Run DB inspect for the tx (if script exists)
if [[ -f scripts/db_inspect_ml.py ]]; then
  echo "### Running scripts/db_inspect_ml.py for tx $TX_ID"
  "$PY" scripts/db_inspect_ml.py --tx "$TX_ID" > "$DB_INSPECT" 2>&1 || true
  tail -n 200 "$DB_INSPECT" || true
fi

# 8) Final summary & log pointers
echo ""
echo "### RUN COMPLETE"
echo "Transaction id: $TX_ID"
echo "Logs and outputs:"
echo " - uvicorn: $UVICORN_LOG"
echo " - worker:  $WORKER_LOG"
echo " - local-explain: /tmp/local_explain.json"
echo " - lime-explain:  /tmp/lime_explain.json"
echo " - ml/explain response: printed above"
echo " - db inspect: $DB_INSPECT (if script available)"
echo ""
if [[ "$FOUND" -eq 1 ]]; then
  if [[ "$WORKER_STARTED" -eq 1 ]]; then
    echo "FINAL STATUS: PASS — anomaly/explanation persisted (worker started)."
  else
    echo "FINAL STATUS: PASS — anomaly/explanation persisted (worker skipped)."
  fi
  exit 0
else
  if [[ "$WORKER_STARTED" -eq 1 ]]; then
    echo "FINAL STATUS: WARNING/FAIL — explanation not persisted in time (worker started)."
  else
    echo "FINAL STATUS: WARNING/FAIL — explanation not persisted in time (worker skipped)."
  fi
  exit 4
fi
