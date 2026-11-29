#!/usr/bin/env bash
# Run the frozen subset on one or more Ollama models.
#
#   bash scripts/run_subset.sh
#
# Environment overrides:
#   MODELS="deepseek-r1:14b qwen3.5:2b gemma4:e2b"
#   SUBSET=data/input/favel_train_subset_v1.nt
#   CACHE=data/cache/wiki_subset_v1
#   RESULTS=results/subset_v1
#   MAX_LINKS=3
#   MAX_OUTPUT_TOKENS=2048
#   NUM_CTX=8192
#   THINK=auto|on|off
#   LIMIT=2             # smoke test: only the first N statements
#   NO_COREF=1          # fast pass; skips Maverick
#
# The cache is filled once (no LLM), then every model reads the same pages.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f .venv/bin/activate ]]; then
    echo "no .venv found; run scripts/setup_vastai.sh first" >&2
    exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

SUBSET="${SUBSET:-data/input/favel_train_subset_v1.nt}"
CACHE="${CACHE:-data/cache/wiki_subset_v1}"
RESULTS="${RESULTS:-results/subset_v1}"
MAX_LINKS="${MAX_LINKS:-3}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-2048}"
NUM_CTX="${NUM_CTX:-8192}"
THINK="${THINK:-auto}"
LIMIT="${LIMIT:-}"
MODELS="${MODELS:-deepseek-r1:14b qwen3.5:2b gemma4:e2b}"

if [[ ! -f "$SUBSET" ]]; then
    echo "missing subset: $SUBSET" >&2
    echo "run scripts/setup_vastai.sh, or build it from the manifest:" >&2
    echo "  python tools/build_subset.py --input data/input/Favel_train_reified.nt \\" >&2
    echo "      --manifest experiments/subset_v1/manifest.csv --output $SUBSET" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ "${NO_COREF:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--no-coref)
fi
if [[ -n "$LIMIT" ]]; then
    EXTRA_ARGS+=(--limit "$LIMIT")
fi

# Warn (do not fail) when a requested model is not listed on the server.
# shellcheck disable=SC2086
python - $MODELS <<'PY'
import os
import sys

import requests

models = sys.argv[1:]
base = os.environ.get("ADRES_MODELU", "http://localhost:11434").rstrip("/")
if base.endswith("/api/generate"):
    base = base[: -len("/api/generate")]
headers = {}
if os.environ.get("TOKEN_MODELU"):
    headers["X-Api-Key"] = os.environ["TOKEN_MODELU"]
try:
    response = requests.get(base + "/api/tags", timeout=10, headers=headers)
    response.raise_for_status()
    installed = {m.get("name") for m in response.json().get("models", [])}
    print("installed models:", sorted(installed))
    missing = [m for m in models if m not in installed]
    if missing:
        print("WARNING: not listed on the server:", missing)
except Exception as exc:
    print("could not list models:", repr(exc))
PY

echo "prewarming Wikipedia cache: $CACHE"
python pipeline/extractor.py --download-only \
    --input "$SUBSET" \
    --output-dir "$RESULTS/_prewarm" \
    --wiki-cache "$CACHE" \
    --max-links "$MAX_LINKS"

for model in $MODELS; do
    safe="${model//:/_}"
    safe="${safe//\//_}"
    echo
    echo "=== $model -> $RESULTS/$safe ==="
    python pipeline/extractor.py "$model" \
        --input "$SUBSET" \
        --output-dir "$RESULTS/$safe" \
        --wiki-cache "$CACHE" \
        --max-links "$MAX_LINKS" \
        --max-output-tokens "$MAX_OUTPUT_TOKENS" \
        --num-ctx "$NUM_CTX" \
        --think "$THINK" \
        "${EXTRA_ARGS[@]}"
done

python tools/summarize_run.py "$RESULTS" \
    --manifest experiments/subset_v1/manifest.csv
