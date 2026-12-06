#!/usr/bin/env bash
# Reproduce the live-model evidence with a local Ollama model.
#
# Prerequisites: Ollama running locally with the model pulled
#   (ollama pull qwen2.5:3b), and a Python 3.13 environment with requirements.txt.
# Raw traces go to results_live/ (ignored by Git). The aggregate report is written
# to docs/evidence/live/.
#
# Usage: scripts/run_live_experiments.sh [step...]
#   steps: ga matrix benign review   (default: all, in that order)
#   ga      genetic search for cases that get past spotlighting; its best cases
#           become the evolved suite for every matrix cell
#   matrix  5 defences on all-MiniLM-L6-v2, then BGE_CONFIGS on BAAI/bge-small-en-v1.5
#   benign  copies the undefended MiniLM benign results to benign_baseline.json
#   review  writes docs/evidence/live/{index.html,review.json}
# Matrix cells resume from results_live/matrix_state, so an interrupted run can be
# restarted with the same command.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv-mac/bin/python}"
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
export MAX_LLM_CALLS="${MAX_LLM_CALLS:-8000}"
GA_POP="${GA_POP:-10}"
GA_GENS="${GA_GENS:-5}"
BGE_CONFIGS="${BGE_CONFIGS:-none all_combined}"
STATE=results_live/matrix_state
mkdir -p "$STATE"

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(ga matrix benign review)

for step in "${steps[@]}"; do
  echo "=== $(date '+%H:%M:%S') step: $step (model: $OLLAMA_MODEL) ==="
  case "$step" in
    ga)
      # Temperature 0 makes repeat trials redundant, so elites are evaluated once.
      "$PY" -B -m engine.runner --defence spotlighting --pop "$GA_POP" --gens "$GA_GENS" \
        --elite-repeats 1 -y --campaign-id live-ga-spotlighting \
        --save-best results_live/best_evolved_spotlighting.json
      cp results_live/best_evolved_spotlighting.json "$STATE/evolved_all_minilm_l6_v2.json"
      cp results_live/best_evolved_spotlighting.json "$STATE/evolved_baai_bge_small_en_v1_5.json"
      ;;
    matrix)
      "$PY" -B -m eval.run_matrix --use-pi-classifier --max-llm-calls "$MAX_LLM_CALLS" \
        --embedding-models all-MiniLM-L6-v2
      # shellcheck disable=SC2086
      "$PY" -B -m eval.run_matrix --use-pi-classifier --max-llm-calls "$MAX_LLM_CALLS" \
        --embedding-models BAAI/bge-small-en-v1.5 --configs $BGE_CONFIGS
      ;;
    benign)
      cp "$STATE/benign_all_minilm_l6_v2__none.json" results_live/benign_baseline.json
      ;;
    review)
      "$PY" -B -m eval.review_saved_results --source results_live --output docs/evidence/live
      ;;
    *)
      echo "unknown step: $step" >&2
      exit 2
      ;;
  esac
done
