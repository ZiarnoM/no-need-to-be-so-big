#!/usr/bin/env bash
# Everything on a vast.ai GPU instance, in one go:
#
#   bash scripts/vastai_all.sh
#
#   1. system packages (curl, git, zstd, tmux) and uv
#   2. Python venv, requirements, benchmark data, frozen subset (scripts/setup_vastai.sh),
#      skipped when .venv and the subset already exist
#   3. Ollama: installed if missing, server started if not running
#   4. models pulled
#   5. text extraction on the subset (scripts/run_subset.sh, resumable)
#   6. triples + small graphs (scripts/run_triples.sh)
#   7. results packed into ../wyniki.tar.gz (results, caches, logs)
#
# Safe to run again after an interruption: finished pages are skipped and the
# secondary LLM replies are cached. Run it inside tmux (vast.ai SSH sessions
# already are).
#
# Environment overrides:
#   MODELS="deepseek-r1:14b gemma4:e2b"
#   MAX_OUTPUT_TOKENS=4096  NUM_CTX=32768  MAX_LINKS=3  THINK=auto
#   RESULTS=results/subset_v1
#   SKIP_EXTRACTION=1   only redo the triples (step 6) and the archive
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

export MODELS="${MODELS:-deepseek-r1:14b gemma4:e2b}"
export MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-4096}"
export NUM_CTX="${NUM_CTX:-32768}"
export MAX_LINKS="${MAX_LINKS:-3}"
export THINK="${THINK:-auto}"
export RESULTS="${RESULTS:-results/subset_v1}"
export ADRES_MODELU="${ADRES_MODELU:-http://127.0.0.1:11434}"
export PATH="$HOME/.local/bin:$PATH"
ARCHIVE="$(dirname "$ROOT")/wyniki.tar.gz"
LOGS="logs"
mkdir -p "$LOGS"

step() { echo; echo "########## $* ($(date '+%H:%M:%S'))"; }
started=$(date +%s)

# --------------------------------------------------------------------------- #
step "1/7 system packages and uv"
missing=()
for tool in curl git zstd tmux; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if ((${#missing[@]})); then
    apt-get update -qq && apt-get install -y -qq "${missing[@]}"
fi
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || \
    echo "WARNING: nvidia-smi failed, is this a GPU instance?"

# --------------------------------------------------------------------------- #
step "2/7 Python environment and data"
if [[ -f .venv/bin/activate && -f data/input/favel_train_subset_v1.nt ]]; then
    echo ".venv and subset already there, skipping setup"
else
    bash scripts/setup_vastai.sh 2>&1 | tee "$LOGS/setup.log"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# --------------------------------------------------------------------------- #
step "3/7 Ollama"
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
if ! curl -sf "$ADRES_MODELU/api/tags" >/dev/null; then
    echo "starting ollama serve (log: $LOGS/ollama.log)"
    nohup ollama serve >"$LOGS/ollama.log" 2>&1 &
    for _ in $(seq 1 60); do
        curl -sf "$ADRES_MODELU/api/tags" >/dev/null && break
        sleep 1
    done
fi
curl -sf "$ADRES_MODELU/api/tags" >/dev/null || { echo "Ollama did not start" >&2; exit 1; }
echo "Ollama is up at $ADRES_MODELU"

# --------------------------------------------------------------------------- #
step "4/7 models: $MODELS"
for model in $MODELS; do
    ollama pull "$model"
done

# --------------------------------------------------------------------------- #
if [[ "${SKIP_EXTRACTION:-0}" != "1" ]]; then
    step "5/7 text extraction -> $RESULTS"
    bash scripts/run_subset.sh 2>&1 | tee "$LOGS/run_subset.log"
else
    step "5/7 text extraction skipped (SKIP_EXTRACTION=1)"
fi

# --------------------------------------------------------------------------- #
step "6/7 triples and small graphs"
RUNS=""
for model in $MODELS; do
    safe="${model//:/_}"
    safe="${safe//\//_}"
    RUNS="$RUNS $safe"
done
RUNS="$RUNS" bash scripts/run_triples.sh 2>&1 | tee "$LOGS/run_triples.log"

# --------------------------------------------------------------------------- #
step "7/7 checks and archive"
ok=1
for run in $RUNS; do
    if [[ -s "$RESULTS/$run/triples/S_all.nt" ]]; then
        echo "OK   $run: $(wc -l <"$RESULTS/$run/triples/S_all.nt") triples in S_all.nt"
    else
        echo "MISSING $RESULTS/$run/triples/S_all.nt"
        ok=0
    fi
done
grep "done:" "$LOGS/run_triples.log" || true

tar czf "$ARCHIVE" "$RESULTS" data/cache "$LOGS"
echo
echo "archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "total time: $(( ($(date +%s) - started) / 60 )) min"
echo
echo "Download it on your computer, e.g.:"
echo "  scp -P <PORT> root@<IP>:$ARCHIVE ~/"
echo "  cd ~/Studia/7_Semestr/no-need-to-be-so-big && tar xzf ~/wyniki.tar.gz"
if [[ "$ok" != "1" ]]; then
    echo "WARNING: some runs have no triples, check $LOGS/" >&2
    exit 1
fi
