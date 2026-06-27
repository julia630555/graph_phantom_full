#!/usr/bin/env bash
set -euo pipefail

PID_FILE=/tmp/training_node567.pid

if [[ ! -f "$PID_FILE" ]]; then
  echo "PID file not found: $PID_FILE"
  exit 0
fi

PID=$(cat "$PID_FILE")
if [[ -z "$PID" ]]; then
  echo "empty PID in $PID_FILE"
  exit 0
fi

if ps -p "$PID" > /dev/null 2>&1; then
  kill "$PID"
  echo "killed $PID"
else
  echo "worker $PID not running"
fi

rm -f "$PID_FILE"
