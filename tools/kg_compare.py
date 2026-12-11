#!/usr/bin/env python3
"""Compare G with G* / G+ / G** of every model run (before any fact checker).

For each run (dir with triples/S_*.nt from pipeline/triples.py) and each graph
variant, as in the paper:

  G    reference graph (tools/build_kg.py), claim triples removed
  G*   G u S        (primary / REBEL triples)
  G+   G u S'       (secondary / LLM triples)
  G**  G u S u S'

it reports how much new knowledge the model added and, per statement, the
length of the shortest undirected path between subject and object (capped at
--max-len). A path is what path-based fact checkers need as evidence; a model is
as good as the 14B one for the ablation when it closes the same gaps.

When the claims include false statements (truth column 0), it also gives the
AUROC of the simplest path checker, score = 1 / path length (0 if no path).
That is a sanity baseline, not one of the paper's checkers.

  python tools/kg_compare.py --kg data/kg/subset_v1 \\
      --runs results/subset_v1/deepseek-r1_14b results/subset_v1/gemma4_e2b \\
      --out results/subset_v1/kg_compare

Outputs: kg_summary.csv (one row per run x variant), kg_paths.csv (one row per
statement x run x variant).
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict, deque
from pathlib import Path

NT_LINE = re.compile(r"^<([^>]*)> <([^>]*)> (<[^>]*>|\".*\")\s*\.\s*$")
WD = "http://www.wikidata.org/entity/"
VARIANTS = {"G": (), "G*": ("S_primary.nt",), "G+": ("S_secondary.nt",), "G**": ("S_all.nt",)}


def read_nt(path: Path) -> set[tuple[str, str, str]]:
    """Entity-to-entity triples of an N-Triples file (literal objects skipped)."""
    triples = set()
    if not path.exists():
        return triples
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            match = NT_LINE.match(line.strip())
            if match and match.group(3).startswith("<"):
                triples.add((match.group(1), match.group(2), match.group(3)[1:-1]))
    return triples


def adjacency(triples) -> dict[str, set[str]]:
    adj = defaultdict(set)
    for s, _, o in triples:
        if s != o:
            adj[s].add(o)
            adj[o].add(s)
    return adj


def shortest_path(base: dict, extra: dict, source: str, target: str, max_len: int):
    """Undirected BFS over base u extra, or None if longer than max_len."""
    if source == target:
        return 0
    seen, frontier = {source}, [source]
    for depth in range(1, max_len + 1):
        next_frontier = []
        for node in frontier:
            neighbours = base.get(node, set())
            if node in extra:
                neighbours = neighbours | extra[node]
            for neighbour in neighbours:
                if neighbour == target:
                    return depth
                if neighbour not in seen:
                    seen.add(neighbour)
                    next_frontier.append(neighbour)
        frontier = next_frontier
        if not frontier:
            break
    return None


def auroc(scores: list[float], labels: list[int]):
    """Mann-Whitney AUROC with ties; None unless both classes are present."""
    positives = [s for s, y in zip(scores, labels) if y == 1]
    negatives = [s for s, y in zip(scores, labels) if y == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(wins / (len(positives) * len(negatives)), 4)


def load_claims(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)
                if row.get("subject_qid") and row.get("object_qid")]


def main() -> None:
    parser = argparse.ArgumentParser(description="G vs G*/G+/G** per model run.")
    parser.add_argument("--kg", default="data/kg/subset_v1", help="dir with G.nt and claims.csv")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run dirs (with triples/) or their triples/ dirs")
    parser.add_argument("--out", default=None, help="default: the --kg dir")
    parser.add_argument("--max-len", type=int, default=3)
    args = parser.parse_args()

    kg = Path(args.kg)
    out = Path(args.out) if args.out else kg
    out.mkdir(parents=True, exist_ok=True)
    g = read_nt(kg / "G.nt")
    if not g:
        raise SystemExit(f"empty or missing {kg / 'G.nt'}; run tools/build_kg.py first")
    g_adj = adjacency(g)
    g_pairs = {(s, o) for s, _, o in g} | {(o, s) for s, _, o in g}
    claims = load_claims(kg / "claims.csv")
    print(f"G: {len(g)} edges, {len(g_adj)} nodes; {len(claims)} linked statements")

    base_paths = {}
    for claim in claims:
        base_paths[claim["statement_id"]] = shortest_path(
            g_adj, {}, WD + claim["subject_qid"], WD + claim["object_qid"], args.max_len)

    arms = [("-", "G", None)]
    for run in args.runs:
        run_path = Path(run)
        triples_dir = run_path if run_path.name == "triples" else run_path / "triples"
        for variant in ("G*", "G+", "G**"):
            arms.append((triples_dir.parent.name, variant, triples_dir))

    summary, paths = [], []
    for name, variant, triples_dir in arms:
        files = VARIANTS[variant]
        shallow = set()
        for file in files:
            shallow |= read_nt(triples_dir / file)  # G: no files
        new = shallow - g
        extra = adjacency(new)
        rows = []
        for claim in claims:
            sid = claim["statement_id"]
            length = base_paths[sid] if variant == "G" else shortest_path(
                g_adj, extra, WD + claim["subject_qid"], WD + claim["object_qid"], args.max_len)
            truth = 1 if float(claim.get("truth") or 1) >= 0.5 else 0
            rows.append({"run": name, "variant": variant, "statement_id": sid,
                         "relation": claim.get("relation"), "truth": truth,
                         "path_g": base_paths[sid], "path": length,
                         "gained": base_paths[sid] is None and length is not None
                                   or (length is not None and base_paths[sid] is not None
                                       and length < base_paths[sid])})
        paths.extend(rows)
        true_rows = [r for r in rows if r["truth"] == 1]
        false_rows = [r for r in rows if r["truth"] == 0]

        def share(subset, limit):
            if not subset:
                return None
            hits = sum(1 for r in subset if r["path"] is not None and r["path"] <= limit)
            return round(hits / len(subset), 3)

        summary.append({
            "run": name, "variant": variant,
            "shallow_triples": len(shallow),
            "already_in_g": len(shallow & g),
            "new_triples": len(new),
            "new_pair_links": sum(1 for s, _, o in new if (s, o) not in g_pairs),
            "true_statements": len(true_rows),
            "true_direct": share(true_rows, 1),
            "true_path_le2": share(true_rows, 2),
            f"true_path_le{args.max_len}": share(true_rows, args.max_len),
            "true_gained": sum(1 for r in true_rows if r["gained"]),
            "false_statements": len(false_rows),
            f"false_path_le{args.max_len}": share(false_rows, args.max_len),
            "auroc_shortest_path": auroc(
                [1.0 / r["path"] if r["path"] else 0.0 for r in rows],
                [r["truth"] for r in rows]),
        })

    for file, rows in (("kg_summary.csv", summary), ("kg_paths.csv", paths)):
        with (out / file).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    keys = ["run", "variant", "new_triples", "true_direct", "true_path_le2",
            f"true_path_le{args.max_len}", "true_gained", "auroc_shortest_path"]
    print("  ".join(f"{k:>14}" for k in keys))
    for row in summary:
        print("  ".join(f"{str(row[k]):>14}" for k in keys))
    print(f"-> {out / 'kg_summary.csv'}, {out / 'kg_paths.csv'}")


if __name__ == "__main__":
    main()
