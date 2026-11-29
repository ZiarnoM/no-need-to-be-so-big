#!/usr/bin/env bash
# One-shot setup for a fresh vast.ai (Ubuntu + CUDA) instance.
#
#   bash scripts/setup_vastai.sh
#
# It creates a Python 3.10 venv, installs the pinned requirements, downloads
# the benchmarks and prepares the FAVEL-DS train input. Run it from the repo
# root (the script cd's there itself).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v curl >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
    echo "installing curl/git"
    (apt-get update && apt-get install -y curl git) || true
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "creating .venv (Python 3.10)"
uv venv --python 3.10 .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "GPU:"
(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true)

echo "installing requirements (torch + Maverick; this is the slow step)"
# torch==2.3.1 ships a CUDA 12.1 build; if this instance needs another CUDA,
# install the matching torch wheel first and then the rest of requirements.txt.
uv pip install -r requirements.txt

echo "downloading benchmarks"
tools/download_data.sh

echo "preparing FAVEL-DS train input"
python tools/prepare_input.py \
    data/raw/Favel_train_combined.ttl \
    data/input/Favel_train_reified.nt

echo "rebuilding the frozen subset from the committed manifest"
python tools/build_subset.py \
    --input data/input/Favel_train_reified.nt \
    --manifest experiments/subset_v1/manifest.csv \
    --output data/input/favel_train_subset_v1.nt

echo
echo "checking the Ollama endpoint"
python - <<'PY'
import os
import requests

base = os.environ.get("ADRES_MODELU", "http://localhost:11434").rstrip("/")
if base.endswith("/api/generate"):
    base = base[: -len("/api/generate")]
url = base + "/api/tags"
headers = {}
if os.environ.get("TOKEN_MODELU"):
    headers["X-Api-Key"] = os.environ["TOKEN_MODELU"]
try:
    response = requests.get(url, timeout=10, headers=headers)
    print("Ollama tags endpoint:", response.status_code, url)
    if response.ok:
        print("models:", [m.get("name") for m in response.json().get("models", [])])
except Exception as exc:
    print("Ollama is not reachable:", repr(exc))
    print("Start Ollama on this machine or set ADRES_MODELU/TOKEN_MODELU.")
PY

cat <<'EOF'

Setup done. Next:

  # local Ollama on this machine (optional):
  # curl -fsSL https://ollama.com/install.sh | sh
  # ollama pull deepseek-r1:14b

  # or point at a remote model server:
  export ADRES_MODELU=http://host:port
  export TOKEN_MODELU=...

  # prewarm the Wikipedia cache and run the selected models
  bash scripts/run_subset.sh

  # or run a single model manually
  source .venv/bin/activate
  python pipeline/extractor.py deepseek-r1:14b \
      --input data/input/favel_train_subset_v1.nt \
      --output-dir results/subset_v1/deepseek-r1_14b \
      --wiki-cache data/cache/wiki_subset_v1 --max-links 3

Maverick weights (sapienzanlp/maverick-mes-ontonotes) are downloaded on the
first coreference call; use --no-coref for a fast pass without them.
EOF
