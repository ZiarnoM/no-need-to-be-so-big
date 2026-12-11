#!/usr/bin/env bash
# ShallKnow steps 4-5 on finished extraction runs: triples + small graphs.
#
#   bash scripts/run_triples.sh
#
# Environment overrides:
#   RESULTS=results/subset_v1        dir with one run dir per model
#   RUNS="deepseek-r1_14b gemma4_e2b" run dirs to process (default: all with page records)
#   SECONDARY_MODEL=                 Ollama model for the secondary step;
#                                    empty = the run's own model, "none" = off
#   MANIFEST=experiments/subset_v1/manifest.csv
#   THINK=auto|on|off
#   NUM_CTX=8192
#
# Output: $RESULTS/<run>/triples/ (see pipeline/triples.py). Entity/property
# lookups are cached in data/cache/entity_links.json and shared by all runs.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f .venv/bin/activate ]]; then
    echo "no .venv found; run scripts/setup_vastai.sh first" >&2
    exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

RESULTS="${RESULTS:-results/subset_v1}"
MANIFEST="${MANIFEST:-experiments/subset_v1/manifest.csv}"
THINK="${THINK:-auto}"
NUM_CTX="${NUM_CTX:-8192}"
SECONDARY_MODEL="${SECONDARY_MODEL:-}"

if [[ -z "${RUNS:-}" ]]; then
    RUNS=""
    for dir in "$RESULTS"/*/; do
        name="$(basename "$dir")"
        [[ "$name" == _* ]] && continue
        [[ -f "$dir/run_config.json" ]] && RUNS="$RUNS $name"
    done
fi

EXTRA_ARGS=()
if [[ -n "$SECONDARY_MODEL" ]]; then
    EXTRA_ARGS+=(--secondary-model "$SECONDARY_MODEL")
fi

for run in $RUNS; do
    echo
    echo "=== $RESULTS/$run -> $RESULTS/$run/triples ==="
    python pipeline/triples.py "$RESULTS/$run" \
        --manifest "$MANIFEST" \
        --think "$THINK" \
        --num-ctx "$NUM_CTX" \
        "${EXTRA_ARGS[@]}"
done
