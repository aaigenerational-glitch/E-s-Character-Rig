#!/bin/sh
# E's Char Rig Studio launcher (macOS/Linux)
set -e
cd "$(dirname "$0")/.."
for py in python3 python /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$py" >/dev/null 2>&1; then
    exec "$py" app/server.py "$@"
  fi
done
echo "Python 3.9+ not found. Install it, then: python3 -m pip install -r requirements.txt" >&2
exit 1
