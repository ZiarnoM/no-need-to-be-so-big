# Ablation study: can a small LLM replace `deepseek-r1:14b` in ShallKnow?

*Report date: 2026-12-11. Data: `results/subset_v1/` (extraction run on commit `8417c54`), Wikidata subgraph `data/kg/subset_v1/`.*

## 1. Goal

ShallKnow ("No Need to Be a Know-It-All: Fact Checking with Shallow Knowledge", ESWC 2026) enriches a knowledge graph with "shallow" facts extracted from Wikipedia, and path-based fact checkers then use the enriched graph. An LLM appears in two places in that pipeline:

- **f_LLM** keeps only the paragraphs relevant to the claim and simplifies them.
- **h_LLM** extracts extra triples when the seq2seq extractor finds too few.

The paper uses `deepseek-r1:14b`. **The question of this ablation:** if we swap it for the ~2B `gemma4:e2b`, how much extracted knowledge do we lose, and how much compute do we save?

## 2. Setup

| | |
|---|---|
| Data | Frozen subset of FAVEL-DS (train): **33 true statements**, 3 per relation, 11 relations (`experiments/subset_v1/manifest.csv`) |
| Articles | Wikipedia pages of subject and object plus up to 3 linked pages (`MAX_LINKS=3`), from one shared cache, so both models see identical input |
| Models | `deepseek-r1:14b` (baseline) and `gemma4:e2b` (candidate), served by Ollama with `think=auto`, `num_ctx=32768` and `max_output_tokens=4096` |
| Hardware | 1× RTX 4090 (24 GB), vast.ai |
| Steps 1–3 | Article collection → f_LLM simplification → Maverick coreference (`pipeline/extractor.py`) |
| Steps 4–5 | REBEL (`Babelscape/rebel-large`) primary extraction. Secondary spaCy NER + h_LLM extraction runs when #triples < ⅔·#sentences (`pipeline/triples.py`) |
| Reference graph G | Local Wikidata subgraph around the claim entities: 1-hop out, capped in-edges, and induced edges among neighbours. **77,244 edges, 37,105 nodes, 479 predicates.** Every edge between a claim's subject and object was removed (`--drop-pair-edges`) (`tools/build_kg.py`) |
| Comparison | G vs G* = G ∪ S per model: shortest undirected path between subject and object (`tools/kg_compare.py`) |
| Statistics | Paired exact McNemar test over the 33 statements |

Both models ran with identical settings, input and code version. The only variable is the LLM.

## 3. Results

### 3.1 Text stage (f_LLM + coreference)

| Metric | deepseek-r1:14b | gemma4:e2b |
|---|---:|---:|
| Pages processed | 241 | 241 |
| Pages with relevant content (not "No Response") | **58** | 41 |
| Statements with ≥ 1 relevant page | 31/33 | 31/33 |
| Call errors / truncated outputs | 0 / 0 | 0 / 0 |
| Mean generated tokens per call | 328 | 378 |
| Mean seconds per call | 4.93 | **1.32** |
| Total LLM time | 1187 s | **318 s** (3.7× faster) |

Coverage at the statement level is identical: both models cover 31/33, and they disagree on 2 statements each way (McNemar p = 1.0). But gemma marks more pages as irrelevant, so it passes on about 30% fewer pages of text.

### 3.2 Triple extraction (small graphs)

| Metric | deepseek-r1:14b | gemma4:e2b |
|---|---:|---:|
| Triples extracted (incl. duplicates across pages) | 605 | 331 |
| Unique triples in S | **429** | 298 |
| Schema-aligned (Wikidata property) | 408 | 275 |
| Statements with a small graph | 31 | 31 |
| Claim triple (s, p, o) extracted verbatim | **18/33** | 13/33 |
| Subject and object connected in the small graph | **27/33** | 18/33 |
| Secondary extraction (h_LLM) triggered | 0 pages | 0 pages |

Paired tests:

- Claim triple: the models disagree on 7 statements, deepseek only on 6 and gemma only on 1. McNemar **p = 0.125**.
- Subject–object connected: they disagree on 11 statements, deepseek only on 10 and gemma only on 1. McNemar **p = 0.012**.

Overlap between the models' triple sets is low: 82 shared triples, Jaccard = 0.13. The two models do not give the same facts, one more than the other. They put different text in front of REBEL.

### 3.3 Reference graph G vs augmented graph G*

| Variant | New triples (not in G) | Direct s–o link | Path ≤ 2 | Path ≤ 3 |
|---|---:|---:|---:|---:|
| G (Wikidata only) | – | 0/33 (0%) | 28/33 (85%) | 33/33 (100%) |
| G* deepseek-r1:14b | 318 | **24/33 (73%)** | **33/33 (100%)** | 33/33 |
| G* gemma4:e2b | 233 | 18/33 (55%) | 31/33 (94%) | 33/33 |

- Of the extracted triples, 76 (deepseek) and 41 (gemma) were already in G. That is consistent with the paper's observation that part of the shallow knowledge duplicates the KG.
- Direct link: both models give 16 statements, deepseek only 8 and gemma only 2. McNemar **p = 0.109**.
- G+ and G** equal G and G* here, because S' is empty (see 4.3).

Direct s–o links in G*, per relation (3 statements each):

| Relation | deepseek | gemma |
|---|---:|---:|
| affiliation | 3 | 1 |
| award received | 2 | 0 |
| cast member | 2 | 2 |
| director | 3 | 3 |
| head of government | 3 | 2 |
| is the study of | 2 | 2 |
| located in the administrative territorial entity | 3 | 3 |
| place of birth | 1 | 1 |
| place of death | 2 | 1 |
| producer | 2 | 2 |
| production company | 1 | 1 |
| **Total** | **24** | **18** |

### 3.4 Faithfulness (earlier run, same settings)

Faithfulness of the simplified pages was judged in an earlier run with the same configuration. That evaluation was an ad-hoc LLM judge and is not yet scripted in the repo.

| | deepseek-r1:14b | gemma4:e2b |
|---|---:|---:|
| Pages strictly faithful | 61% | 68% |
| Ungrounded pages (content not in the source) | 7 | 0 |

The 14B reasoning model writes more, but it also hallucinates more. The small model is more conservative.

## 4. Discussion

### 4.1 What the ablation shows

1. **Gemma retains about ¾ of the knowledge** of the 14B model: 233 vs 318 new triples and 18 vs 24 direct links, for **~27% of the LLM compute time**.
2. **The loss is concentrated in specific relations.** Gemma does well on film and location relations (director, cast, producer, located in), but loses most on `affiliation` and `award received`. These relations need the model to keep "background" paragraphs, such as a career section or a list of honours, that are not obviously about the claim. A small model discards them as irrelevant.
3. **Text-level metrics hide the difference.** Statement coverage (31 vs 31) and faithfulness even favour gemma. Only the graph-level metrics (connected 27 vs 18, p = 0.012) reveal the gap. The ablation must therefore be judged at the graph or fact-checking level, not at the text level.
4. **More is not strictly better.** The 14B model gives more triples, but also more ungrounded pages (7 vs 0). Some of its extra links may be noise. Whether they help or hurt fact checking can only be measured with false statements (see 4.3).

### 4.2 Verdict (preliminary)

On this subset, `gemma4:e2b` is a **viable but lossy** replacement. It is 3.7× faster and more faithful, but it connects claim entities in noticeably fewer cases. The effect on the subject–object connection is statistically significant (p = 0.012). The effect on the verbatim claim triple and on direct links in G* goes the same way but is not significant at n = 33 (p ≈ 0.11–0.13).

A reasonable deployment trade-off is to use gemma for "location/film"-type relations, where it matches the 14B. Before claiming the small model is *sufficient*, the effect on actual fact-checking accuracy must be measured.

### 4.3 Critique of the current study (feedback)

**Methodology gaps.** These limit what we can conclude.

- **No false statements, hence no AUROC.** The subset contains only true facts, so we measure recall-like quantities only. The paper's metric is the AUROC of path-based fact checkers, and that requires false statements. More links from the 14B might also connect *false* pairs, which would cancel the advantage. **This is the single most important gap.**
- **Small sample.** n = 33 (3 per relation) gives low statistical power. Per-relation numbers (n = 3) are anecdotal.
- **h_LLM never ran.** REBEL always produced at least ⅔·#sentences triples on the simplified pages, so the secondary extraction never triggered and S' is empty. The ablation therefore covers only f_LLM; the model's effect on novel-property extraction (G+) is untested. Lowering θ, or forcing secondary extraction for one run, would cover it.
- **Path ≤ 3 is uninformative.** It is already 100% in G, because the induced subgraph is dense around hub entities. Only direct and ≤ 2 paths discriminate between the arms. A proper fact checker (PredPath, COPAAL-like) would weight paths by predicate, not just by length.
- **Faithfulness is not reproducible yet.** It comes from an earlier, ad-hoc judge, not from this run.

**Implementation deviations from the paper.** These should be stated in the final report.

- REBEL only: Relik was not used.
- Entity linking goes through Wikipedia titles, not mGENRE.
- No domain/range filtering.
- G is a local Wikidata subgraph, not the full dump.
- Single run per model (deterministic decoding, but no seeds or variance estimate).
- The train split is used, not test.

**What went well.**

- Identical cached input, deterministic extraction (the offline re-run is byte-identical) and a frozen subset, so the comparison is clean and reproducible.
- The end-to-end pipeline runs in about 30 min on one rented GPU (`scripts/vastai_all.sh`).
- Paired design, so McNemar tests are valid.

## 5. Recommended next steps

1. **Subset v2 with false statements.** For each true statement, take the paired false statement from FAVEL-DS (same subject, replaced object), giving 33 + 33. Extract per entity, so true and false facts get the same treatment.
2. **Fact checker + AUROC** (`tools/factcheck.py`): Adamic–Adar, Jaccard, Katz (length ≤ 3), and a PredPath-like path-feature classifier, on G, G*, G+ and G** per model. Report ΔAUROC(model) with bootstrap confidence intervals. This is the paper's metric and the real answer to the ablation question.
3. **Exercise h_LLM.** Run once with secondary extraction forced, to ablate the second LLM call as well (a 2×2 of f_LLM × h_LLM over 14B and gemma).
4. **Scripted faithfulness judge** (`tools/judge_faithfulness.py`) on this run, plus manual precision on a sample of ~50 triples per model.
5. **More arms:**
   - a "0B" baseline (REBEL on raw text, no LLM), which shows how much the LLM step contributes at all;
   - one mid-size model (~4–8B), to locate where the quality drop happens.
6. **Larger n** (e.g. 10 per relation), so the per-relation differences can be tested.

## 6. Reproducibility

```bash
# GPU host (vast.ai): text extraction + triples for both models
bash scripts/vastai_all.sh
# locally: reference graph and comparison
python tools/build_kg.py --manifest experiments/subset_v1/manifest.csv \
  --triples results/subset_v1/*/triples/triples.jsonl --drop-pair-edges
python tools/kg_compare.py --kg data/kg/subset_v1 \
  --runs results/subset_v1/deepseek-r1_14b results/subset_v1/gemma4_e2b --out results/subset_v1/_kg
```

| File | Contents |
|---|---|
| `results/subset_v1/summary.csv` | Text-stage metrics per model |
| `results/subset_v1/<model>/triples/graph_stats.csv` | Per-statement small-graph statistics |
| `results/subset_v1/_kg/kg_summary.csv` | G vs G* summary |
| `results/subset_v1/_kg/kg_paths.csv` | Per-statement path lengths |
| `results/subset_v1/_logs/` | Run logs |
