# Fixed subset v1 — FAVEL-DS train

A frozen, stratified sample of **33 true statements** (3 per relation) used for the
model comparison. The sample is drawn before any model is run and must not be
changed after seeing model outputs.

## Source

- Dataset: FAVEL-DS **train** (`data/raw/Favel_train_combined.ttl`)
- Prepared input: `data/input/Favel_train_reified.nt`
  (Wikidata QIDs mapped to English Wikipedia titles / DBpedia IRIs)
- Input SHA-256: `abfc39d13e886b7efd90876cd5feaffc0ac253f71f4420407c481e91bdf4b007`
- Seed: `42`, target: `3` statements per relation

## Sampling frame

From the 380 true statements in FAVEL-DS train, keep only:

- clean reified statements (exactly one subject, predicate, object and truth value)
- `hasTruthValue == 1.0` (the extractor ignores false statements)
- both subject and object mapped to an English Wikipedia article
- subject != object, no duplicate statements

Result: **363 usable statements** over 11 relations. The 17 dropped ones are
entities without an English article or not fully mapped.

## Fairness rules

1. **Model-independent** — only dataset/Wikipedia metadata is used; no LLM calls.
2. **Equal per relation** — 3 statements from each of the 11 relations.
3. **Size spread** — candidates in each relation are split into article-size
   tertiles (`max(subject article length, object article length)`) and one
   statement is taken from each tertile (1 short / 1 medium / 1 long).
4. **Evidence spread** — the number of picks where the object is mentioned in
   the subject article is set to the relation's own evidence rate
   (`round(k * frame_rate)`), so easy and hard cases are mixed in proportion.
5. **Entity diversity** — every selected statement has a distinct subject.
6. **Reproducible** — deterministic candidate order + per-relation seeded RNG;
   `tools/make_subset.py` with `--seed 42` reproduces this manifest exactly.

## Result

- 33 statements, 3 per relation, 33 distinct subjects.
- Evidence rate: **0.606** selected vs **0.595** in the frame.
- Median statement size: **16,801** selected vs **16,801** in the frame.
- Size bins: **11 / 11 / 11** (short / medium / long), i.e. 1 per bin per relation.
- All 33 statements are true; 0 false.

See `balance_report.csv` for the per-relation comparison.

## Files

| File | Commit? | Description |
|---|---|---|
| `candidates.csv` | yes | metadata for all 380 true statements (lengths, links, evidence) |
| `manifest.csv` | yes | the 33 selected statements with stratum annotations |
| `selection_config.json` | yes | seed, input hash, frame/subset sizes, per-relation counts |
| `balance_report.csv` | yes | subset vs frame, per relation and overall |
| `data/input/favel_train_subset_v1.nt` | no (gitignored) | filtered input for the extractor |
| `data/cache/wiki_subset_v1/` | no (gitignored) | cached Wikipedia pages shared by all model runs |

## Regenerate

To rebuild only the filtered `.nt` from the committed manifest (no re-sampling,
recommended on a fresh machine):

```bash
python tools/build_subset.py \
    --input data/input/Favel_train_reified.nt \
    --manifest experiments/subset_v1/manifest.csv \
    --output data/input/favel_train_subset_v1.nt
```

To reproduce the manifest itself from the raw data:

```bash
python tools/prepare_input.py data/raw/Favel_train_combined.ttl data/input/Favel_train_reified.nt

python tools/wiki_meta.py \
    --input data/input/Favel_train_reified.nt \
    --cache data/cache/wiki_subset_v1 \
    --out experiments/subset_v1/candidates.csv \
    --link-cap 50

python tools/make_subset.py \
    --input data/input/Favel_train_reified.nt \
    --candidates experiments/subset_v1/candidates.csv \
    --output data/input/favel_train_subset_v1.nt \
    --per-relation 3 --seed 42 \
    --manifest experiments/subset_v1/manifest.csv \
    --balance experiments/subset_v1/balance_report.csv
```

The second command is cached, so reruns only fetch missing pages.

## Notes / limitations

- `subj_links` / `obj_links` in `candidates.csv` are capped at `--link-cap 50`.
  They are reported for information and are **not** used for stratification.
  The extractor's `--max-links` must be <= 50 when it reads this cache.
- The truth labels are inherited from the published benchmark, not re-annotated.
  Known label noise and wrong Wikidata mappings are reported as limitations.
- This subset covers true statements only; a balanced true/false evaluation set
  (for the downstream fact checker) is a separate artifact.
