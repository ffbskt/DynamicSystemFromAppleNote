#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROMPT="${1:-Explain transformers simply.}"

"$SCRIPT_DIR/bin/ollama" run gemma3:270m "$PROMPT"
