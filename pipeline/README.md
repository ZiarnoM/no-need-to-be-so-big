# pipeline/ — experiment harness

This is the runnable, instrumented version of the ShallKnow extraction step used
for the model comparison. It is deliberately **separate from `shallknow/`**,
which stays as the frozen original.

```
shallknow/   original extraction code (paper's logic + the team's plumbing changes)
pipeline/    our harness: same extraction recipe, reproducible and instrumented
```

## Provenance

- `shallknow/` was copied from the official ShallKnow repository
  (<https://github.com/dice-group/ShallKnow>, commit `c53f4ab`, `scripts/` folder).
- Commit `106954d` made only plumbing changes there: CLI input/output, output-dir
  bookkeeping, Wikipedia `User-Agent`, CUDA/CPU device and env-based Ollama
  endpoint (this also removed a hardcoded API key).
- `pipeline/extractor.py` and `pipeline/llm_client.py` started from that code and
  add the experiment harness changes listed below. They are not imported by
  `shallknow/`.

## Unchanged extraction recipe

The following are identical to `shallknow/`:

- the relation prompt (`generate_relationship_prompt`);
- Wikipedia fetching and `clean_text`;
- MD5 content-dedup (`processed_hashes`);
- Maverick coreference and `generate_resolved_text`;
- iterating subject/object pages plus their linked pages (`--max-links`);
- keeping only true (`hasTruthValue == 1.0`) statements.

## Harness / performance only (no effect on the extracted text)

- lazy `torch` / `spacy` / Maverick imports, so `--download-only` and `--help`
  do not need the heavy dependencies;
- shared Wikipedia page cache (`--wiki-cache`) and `--download-only`, so every
  model sees the same page text;
- timeouts and retries around the Ollama and Wikipedia calls;
- per-call `calls.jsonl`, `run_config.json` and extra metadata fields;
- finite `keep_alive` (model residency), `--no-coref` fast path;
- CLI options for the harness.

## Behaviour-affecting differences

These can change the extracted text or the output files, compared with
`shallknow/`:

| Topic | Original (`shallknow/`) | This harness |
|---|---|---|
| temperature | sent at top level (normally ignored by Ollama, so the model default applied) | sent in `options`, so `temperature=0` is actually applied |
| generation budget | not set | `num_predict=2048` (configurable) |
| context window | not set | `num_ctx=8192` (configurable) |
| thinking | not sent | `auto` by default; `--think on/off` optional |
| response text | prefixed with `"LLM Output: "` | raw cleaned text |
| empty / API error | `"No response received."` / `"API error: …"` | empty text + `error` field; page skipped |
| save order | linked pages first, then the entity page | entity page first, then linked pages |
| coreference failure | page skipped | raw LLM text kept |
| coreference on `No Response` | always runs | skipped |
| statement order | rdflib order; sorted only with `--limit` | always sorted |
| bookkeeping keys | raw title for entities, normalized for links | normalized everywhere |
| output filenames | raw title for entities, lowercased for links | sanitized, case-preserving |
| malformed statements | first value taken | requires exactly one S/P/O/truth |
| resume | links of already-processed pages are lost | links are revisited |

Consequences for the experiment:

- **Across models** (14B baseline vs smaller models) the comparison is fair: all
  arms use this same harness, cache, order, prompt, temperature and token limits.
- **Against the paper** it is not an exact reproduction. The temperature,
  `num_predict`, `num_ctx`, save order and response-prefix differences must be
  reported as deviations.

## Run

```bash
# no LLM: fill the shared cache
python pipeline/extractor.py --download-only \
    --input data/input/favel_train_subset_v1.nt \
    --output-dir results/subset_v1/_prewarm \
    --wiki-cache data/cache/wiki_subset_v1 --max-links 3

# one model
python pipeline/extractor.py deepseek-r1:14b \
    --input data/input/favel_train_subset_v1.nt \
    --output-dir results/subset_v1/deepseek-r1_14b \
    --wiki-cache data/cache/wiki_subset_v1 --max-links 3
```

`pipeline/extractor.py` imports `llm_client.py` from the same directory, so run
it as a script (the directory is put on `sys.path` automatically).
