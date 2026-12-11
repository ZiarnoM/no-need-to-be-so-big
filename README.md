# No Need to Be So Big

Semantic Web course project (PUT, 2026/27).

We reproduce the knowledge-extraction part of **ShallKnow**
([paper](https://papers.dice-research.org/2026/ESWC_shallknow/public.pdf),
[code](https://github.com/dice-group/ShallKnow)) and then check how far the 14B LLM used
there (`deepseek-r1:14b`) can be replaced with smaller, quantized models before the quality
of the extracted shallow knowledge drops.

Team: Bartosz Tarnachowicz, Piotr Szymiec, Michał Żarnowski, Cezary Suchorski, Piotr Renk

## Repository layout

```
shallknow/      frozen original extraction code (reference implementation)
pipeline/       our experiment harness (same extraction recipe; cache, metadata, deterministic order)
tools/          our helper scripts (data download, input preparation, subset sampling, model check)
data/raw/       benchmark files from Zenodo (not in git, use tools/download_data.sh)
data/input/     inputs prepared for the extractor (not in git)
data/cache/     cached Wikipedia pages shared by the subset sampler and the extractor (not in git)
experiments/    frozen subsets: manifest, candidates and balance report (in git)
notebooks/      exploratory analysis (figures in notebooks/figures/)
dashboard/      the EDA results as an interactive page (React)
scripts/        one-shot setup and run scripts (e.g. for a vast.ai GPU host)
results/        outputs of the runs (not in git)
```

## Setup

Python 3.10 (same as upstream; the pinned torch 2.3.1 has no wheels for Python 3.13+).

```bash
uv venv --python 3.10 .venv        # or: python3.10 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt # or: pip install -r requirements.txt
```

`requirements.txt` is a subset of the upstream one, without the CUDA-only packages, so it
installs on macOS as well as on Linux.

### LLM

The extractor talks to an [Ollama](https://ollama.com) server.

- local Ollama: `ollama pull deepseek-r1:14b`, nothing else to set
- remote Ollama behind an API-key gateway: set `ADRES_MODELU` (base URL, e.g. `http://my-server:11434`)
  and `TOKEN_MODELU` (sent as `X-Api-Key`). Keep the token in your shell profile, never in the repo.

`tools/check_model.sh` shows if the server is reachable and which models it has.

## Data

```bash
tools/download_data.sh
python tools/prepare_input.py data/raw/BPDP_train_reified_wikidata_final.ttl data/input/BPDP_train_reified.nt
```

The Zenodo files ([record 15390036](https://zenodo.org/records/15390036)) use Wikidata IRIs,
but the extractor builds Wikipedia article titles from the subject/object IRIs (it was written
for the DBpedia version of the benchmarks). `prepare_input.py` maps every Wikidata entity to its
English Wikipedia title and writes it back as `http://dbpedia.org/resource/<Title>`.
Entities without an English article are left unchanged and later skipped by the extractor
(9 of 125 in BPDP train, 15 of 136 in BPDP test).

### Datasets

We use **FAVEL-DS** as the main dataset and **BPDP** for quick tests, both from the paper.
FactBench Mix is left out: in the published files about half of its statements are broken
(true and false statements merged under one IRI). Details in the exploratory analysis below.

### Fixed subset

Full runs take hundreds of hours, so the model comparison uses one frozen sample:
**33 true FAVEL-DS train statements, 3 per relation** (seed 42), in
`experiments/subset_v1/`. The sample is stratified by article size (one short / medium /
long per relation) and by whether the object is mentioned in the subject article, with
distinct subjects. The manifest, the candidate metadata and the balance report are
committed together with a selection config; the filtered input and the shared Wikipedia
cache are generated:

```bash
python tools/wiki_meta.py \
    --input data/input/Favel_train_reified.nt \
    --cache data/cache/wiki_subset_v1 \
    --out experiments/subset_v1/candidates.csv --link-cap 50

python tools/make_subset.py \
    --input data/input/Favel_train_reified.nt \
    --candidates experiments/subset_v1/candidates.csv \
    --output data/input/favel_train_subset_v1.nt \
    --per-relation 3 --seed 42 \
    --manifest experiments/subset_v1/manifest.csv \
    --balance experiments/subset_v1/balance_report.csv
```

On a fresh machine, rebuild the exact frozen sample from the committed manifest
(no re-sampling):

```bash
python tools/build_subset.py \
    --input data/input/Favel_train_reified.nt \
    --manifest experiments/subset_v1/manifest.csv \
    --output data/input/favel_train_subset_v1.nt
```

See `experiments/subset_v1/README.md` for the sampling rules and the balance table.

## Exploratory analysis

```bash
tools/download_data.sh
cd notebooks && jupyter lab 01_eda.ipynb
```

`notebooks/01_eda.ipynb` checks the published files against the paper, looks at relations and
entities, how the false statements were made, Wikipedia coverage, the cost of a full ShallKnow run
and whether the Wikipedia text contains evidence for the statements. The first run queries the
Wikidata and Wikipedia APIs (a few minutes); responses are cached in `data/cache/`.

Main findings:

- FactBench on Zenodo: ~51% of the statements are merged, so the dataset is not usable as published.
- BPDP: all false statements swap place of birth and place of death; FAVEL-DS: false statements replace the object.
- ~10% of the entity mentions in BPDP point to a wrong Wikidata item (London, Rome, Cambridge, ...).
- A full run with one 14B model would take hundreds of hours, so the models will be compared on a fixed subset.

The last cell writes `dashboard/src/data/eda_summary.json`, which the dashboard reads:

```bash
cd dashboard
npm install
npm run dev
```

The charts are [bklit](https://bklit.com) components (shadcn registry) in `dashboard/src/components/charts/`.

## Original vs experiment code

- **`shallknow/`** is the original extraction code, vendored from the paper's repository
  (commit `c53f4ab`). Commit `106954d` added only run plumbing (CLI, output-dir
  bookkeeping, Wikipedia `User-Agent`, device/endpoint env vars). It is frozen as the
  reference implementation.
- **`pipeline/`** is the harness used for the model comparison. It keeps the same prompt,
  Wikipedia fetching/cleaning, content dedup and Maverick coreference, and adds the
  shared page cache, deterministic order, per-call metadata and generation controls.
  The full list of differences is in `pipeline/README.md`.

## Running the paragraph simplification step

```bash
python pipeline/extractor.py deepseek-r1:14b \
    --input data/input/favel_train_subset_v1.nt \
    --output-dir results/subset_v1/deepseek-r1_14b \
    --wiki-cache data/cache/wiki_subset_v1 \
    --max-links 3
```

For each true statement in the input, the script reads the Wikipedia pages of the
subject and the object **and of every page they link to**, asks the LLM to keep only the
text about the two entities, runs coreference resolution (Maverick) on the answer and saves
one JSONL file per page in the output dir. The run is resumable (bookkeeping files are in
the output dir) and deterministic: statements are always processed in sorted order and the
Wikipedia text comes from the shared `--wiki-cache`, so every model sees the same pages.

Useful flags:

- `--download-only` fill the cache without calling an LLM (no torch/Maverick needed)
- `--limit N` only the first N true statements (sorted, so always the same ones)
- `--max-links N` follow at most N links per entity page
- `--no-coref` skip Maverick (fast first pass)
- `--max-output-tokens N` Ollama `num_predict` (default 2048)
- `--num-ctx N` Ollama context window (default 8192)
- `--think on|off|auto` send the Ollama thinking flag

Each run writes one JSONL per page (with `statement`, `relation`, `model`, token and
latency metadata), a `calls.jsonl` with one row per LLM call, and `run_config.json`.
Summarise several runs with:

```bash
python tools/summarize_run.py results/subset_v1 \
    --manifest experiments/subset_v1/manifest.csv
```

`summarize_run.py` reports calls/errors/truncation. `analyze_runs.py` adds the
**useful-coverage** view — statements with at least one non-`No Response` output,
entity vs linked answer rates, per-relation coverage — and writes
`analysis_models.csv`, `analysis_per_relation.csv`, `analysis_statements.csv`:

```bash
python tools/analyze_runs.py results/subset_v1 \
    --manifest experiments/subset_v1/manifest.csv
```

### Results notebook

`notebooks/02_results_analysis.ipynb` is the presentation version. It reads the
run dirs and the faithfulness judgments (`faithfulness_all.csv`) and shows the
model comparison, per-relation coverage, evidence depth, link economics, paired
statistics, all judged pages, groundedness and qualitative examples.

The notebook is committed with saved outputs, so it can be read without
re-running. If you want to execute it, it looks for
`~/vastai_results/results/subset_v1` first and falls back to `results/subset_v1`;
the faithfulness section additionally needs `faithfulness_all.csv` next to the
results (generated during the local analysis and not committed, like the run data).

```bash
cd notebooks
jupyter lab 02_results_analysis.ipynb
```

The CLI writes the analysis CSVs; the notebook writes figures under `figures/`.

## Triples and small graphs

After the extraction runs, `pipeline/triples.py` extracts RDF triples from the
coreference-resolved paragraphs (REBEL, plus an LLM secondary step when REBEL finds
too few) and writes one small graph per statement and the unions S / S' used for
G*, G+ and G**. Details are in `pipeline/README.md`.

```bash
bash scripts/run_triples.sh                      # every run in results/subset_v1
SECONDARY_MODEL=none bash scripts/run_triples.sh # REBEL only
```

## Reference graph G and the comparison G vs G*/G+/G**

The paper appends the shallow triples to the whole Wikidata dump (G). Path-based
fact checkers only look at short paths between a claim's subject and object, so we
build a local Wikidata subgraph instead: all `wdt:` edges of the claim entities and
of every entity in the extracted triples, up to 200 incoming edges per entity, and
the edges between the claim entities' neighbours (paths up to length 3). The claim
triple of every statement is removed from G.

Build G **once, after the triples of all models exist**, so every model is compared
on the same G:

```bash
python tools/build_kg.py \
    --manifest experiments/subset_v1/manifest.csv \
    --triples results/subset_v1/*/triples/triples.jsonl \
    --out data/kg/subset_v1

python tools/kg_compare.py --kg data/kg/subset_v1 \
    --runs results/subset_v1/deepseek-r1_14b results/subset_v1/gemma4_e2b
```

SPARQL answers are cached in `data/cache/wdqs/`; `--offline` rebuilds from the cache
only. Wikidata changes over time, so share `data/kg/subset_v1/` (or the cache) with
the team instead of rebuilding on each machine; `kg_config.json` records the sha256.

`kg_compare.py` writes `kg_summary.csv` (per model and variant: new triples not in G,
share of statements whose subject and object are joined directly / within 2 / within
3 hops, statements that gained a path) and `kg_paths.csv` (per statement). With false
statements in the manifest (`truth` column) it also reports the AUROC of a
shortest-path baseline.

## Running on a GPU host (vast.ai)

On a fresh Ubuntu/CUDA instance:

```bash
git clone <repo> && cd no-need-to-be-so-big
bash scripts/setup_vastai.sh
```

That installs Python 3.10 and the pinned requirements (torch/Maverick), downloads the
benchmarks, prepares the FAVEL-DS train input and rebuilds the frozen subset. `torch==2.3.1`
is the CUDA 12.1 build; if the instance needs a different CUDA, install the matching torch
wheel first and then the rest of `requirements.txt`. Point it at your model server:

```bash
export ADRES_MODELU=http://127.0.0.1:11434   # local Ollama
export TOKEN_MODELU=...                      # only for an API-key gateway
```

Pull the models you plan to compare (or make sure the remote server has them):

```bash
ollama pull deepseek-r1:14b
ollama pull qwen3.5:2b
ollama pull gemma4:e2b
```

Then run the frozen subset:

```bash
bash scripts/run_subset.sh
# or a smoke test with two statements, no coreference
MODELS="deepseek-r1:14b" LIMIT=2 NO_COREF=1 bash scripts/run_subset.sh
```

The script prewarms `data/cache/wiki_subset_v1` once, then runs every model with the same
input, cache, `--max-links` and generation settings. Outputs land in
`results/subset_v1/<model>/`. Maverick weights download on the first coreference call; use
`NO_COREF=1` for a fast pass without them. Disk: venv + torch + Maverick weights need
roughly 10 GB, the subset cache is ~15 MB.

### Changes in `pipeline/`

See `pipeline/README.md` for the complete table. In short:

- shared Wikipedia cache + `--download-only`, deterministic statement order;
- structured output records, `calls.jsonl`, `run_config.json`;
- Ollama options (`temperature`, `num_predict`, `num_ctx`, `think`), timeouts and retries;
- bookkeeping, failed-coreference/API-error handling and resume fixes.

For the model comparison, **all arms use `pipeline/`** with the same cache, order and
settings. The differences that can affect the extracted text (temperature, token limits,
save order, response prefix) are deviations from the paper and are listed in
`pipeline/README.md`.

## Status

- [x] repo structure, environment, data download
- [x] extractor runs end to end on a Mac (tested with `--limit 1 --max-links 2`)
- [x] exploratory analysis of the datasets (milestone 2)
- [x] fixed subset for the model comparison (33 statements, 3 per relation, seed 42; see `experiments/subset_v1/`)
- [x] GPU-host workflow: setup/run scripts, shared Wikipedia cache, deterministic order, per-call metadata
- [x] baseline run with `deepseek-r1:14b`, `gemma4:e2b`, `qwen3.5:2b` (see `notebooks/02_results_analysis.ipynb`)
- [x] triple extraction and per-statement small graphs (`pipeline/triples.py`)
- [x] reference graph G (Wikidata subgraph, `tools/build_kg.py`) and G vs G*/G+/G** comparison (`tools/kg_compare.py`)
- [ ] false statements in the subset
- [ ] path-based fact checking and AUROC per model
