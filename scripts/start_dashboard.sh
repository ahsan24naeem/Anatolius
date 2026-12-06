#!/usr/bin/env bash
# Start the live Antinous dashboard on http://127.0.0.1:8000 against the local model.
#
# Usage: scripts/start_dashboard.sh            # live results, qwen2.5:3b via Ollama
#        scripts/start_dashboard.sh fake       # no model needed: fake backend, archived results
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv-mac/bin/python}"

if [ "${1:-live}" = "fake" ]; then
  export LLM_BACKEND=fake
  export RESULTS_DIR=results
else
  export LLM_BACKEND=ollama
  export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
  export LLM_TEMPERATURE=0.0
  export LLM_SEED=42
  export LLM_TIMEOUT_SECONDS=180
  export LLM_MAX_TOKENS=512
  export RESULTS_DIR=results_live
  export CACHE_DB_PATH=results_live/llm_cache.sqlite
  export SANDBOX_DB_PATH=results_live/sandbox.sqlite
  export CHROMA_PERSIST_DIR=results_live/chroma
  export USE_PI_CLASSIFIER=true
  curl -sf http://127.0.0.1:11434/api/tags >/dev/null || {
    echo "Ollama is not running. Open the Ollama app (or run: ollama serve) and retry." >&2
    exit 1
  }
fi

echo "Dashboard: http://127.0.0.1:8000  (backend: $LLM_BACKEND, results: $RESULTS_DIR)"
exec "$PY" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
