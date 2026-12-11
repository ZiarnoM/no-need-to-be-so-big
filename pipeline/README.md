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

## Triple extraction and small graphs (`triples.py`)

ShallKnow steps 4–5 (paper Sect. 4.5–4.7) on a finished run dir:

```bash
python pipeline/triples.py results/subset_v1/deepseek-r1_14b \
    --manifest experiments/subset_v1/manifest.csv
# all runs at once
bash scripts/run_triples.sh
```

For every useful page (`coref_text_llm` not `No Response`):

1. spaCy sentence split;
2. **primary** extraction: REBEL (`Babelscape/rebel-large`) per sentence, with
   predicates from Wikidata properties (S, for G* = G ∪ S);
3. **secondary** extraction when primary gives fewer than θ = 2/3 · #sentences
   triples: spaCy NER plus the upstream LLM triple prompt (`Prompts/Readme.md`),
   keeping only triples between listed entities (S', for G+ = G ∪ S'). The LLM is
   `--secondary-model` (default: the run's own model; `none` turns the step off);
4. linking: claim entities by their benchmark title (also without the
   `(disambiguator)`), other surface forms by English Wikipedia title (redirects
   followed, disambiguation pages rejected) → Wikidata QID, otherwise
   `http://dice-research.org/entity/<name>`. A predicate maps to `wdt:P…` on an exact
   English label match (or an alias of 2+ words), otherwise
   `http://dice-research.org/P-<phrase>`. Years, dates and numbers become literals.

Output in `<run_dir>/triples/`:

| file | content |
|---|---|
| `triples.jsonl` | every triple with surface forms, IRIs, stage, page and statement |
| `pages.jsonl` | per page: sentences, θ, primary count, secondary trigger, NER list |
| `graphs/<statement_id>.nt` | the **small graph** of one statement (S ∪ S' of its pages) |
| `S_primary.nt`, `S_secondary.nt`, `S_all.nt` | unions for G*, G+, G** |
| `graph_stats.csv` | per statement: size, linked nodes, whether the claim triple is in the graph, subject–object path length |
| `llm_cache.jsonl` | secondary LLM replies; a rerun only calls the LLM for new prompts |

Lookups are cached in `data/cache/entity_links.json`, shared by all runs. With
`--offline` (cache only) a rerun gives identical files.

Deviations from the paper: REBEL only (no Relik), Wikipedia-title linking
instead of mGENRE, no domain/range filter and no dedup against Wikidata yet
(both need the reference graph G).
