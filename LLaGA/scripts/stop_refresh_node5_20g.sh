#!/usr/bin/env bash
set -euo pipefail

PID_FILE=/tmp/refresh_node5_20g.pid
if [[ ! -f "$PID_FILE" ]]; then
  echo "pid file not found: $PID_FILE"
  exit 1
fi

PID=$(cat "$PID_FILE")
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  echo "sent SIGTERM to PID=$PID"
else
  echo "worker not running: PID=$PID"
fi
