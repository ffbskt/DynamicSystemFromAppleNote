#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -x "$SCRIPT_DIR/bin/ollama" ]; then
  echo "Missing $SCRIPT_DIR/bin/ollama"
  exit 1
fi

echo "Starting Ollama on http://127.0.0.1:11434"
exec "$SCRIPT_DIR/bin/ollama" serve
