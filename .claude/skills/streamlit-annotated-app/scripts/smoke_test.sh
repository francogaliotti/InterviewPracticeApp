#!/usr/bin/env bash
# Start the Streamlit app in the background, check its health endpoint, stop it.
# Run from the project root: bash .claude/skills/streamlit-annotated-app/scripts/smoke_test.sh
set -u
PORT="${PORT:-8599}"
LOG="$(mktemp)"

uv run streamlit run app.py --server.headless true --server.port "$PORT" >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT

for _ in $(seq 1 30); do
  if curl -fs "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "OK: app started on port $PORT"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    break
  fi
  sleep 1
done

echo "FAILED: app did not start. Log:"
cat "$LOG"
exit 1
