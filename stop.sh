#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_DIR="${BASALT_DIR:-$SCRIPT_DIR/basalt}"
PORT="${PORT:-8000}"
PIDFILE="$SCRIPT_DIR/logs/basalt.pid"

if [ -f "$PIDFILE" ]; then
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  fi
  rm -f "$PIDFILE"
fi

# Clean up any stray basalt engine/server spawned from this directory
ps -eo pid,args | grep -F "$BASALT_DIR/" | grep -v grep | awk '{print $1}' | xargs -r kill -TERM 2>/dev/null || true

for _ in $(seq 1 15); do
  ss -tlnH 2>/dev/null | awk '{print $4}' | grep -qE "(^|:)${PORT}$" || break
  sleep 1
done

echo "stopped basalt"
