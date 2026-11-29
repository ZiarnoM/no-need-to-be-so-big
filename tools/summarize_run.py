#!/usr/bin/env python3
"""Summarize extractor outputs for one or more model runs.

Reads every immediate subdirectory of RESULTS_DIR that looks like a run
(contains ``calls.jsonl`` or ``run_config.json``) and reports:

  * LLM calls, errors, truncation (done_reason == "length") and latency;
  * pages written, empty outputs and "No Response" rate;
  * statement coverage, optionally compared with a subset manifest;
  * per-relation coverage in a separate CSV.

Usage:
  python tools/summarize_run.py results/subset_v1 \
      --manifest experiments/subset_v1/manifest.csv \
      --out results/subset_v1/summary.csv \
      --per-relation-out results/subset_v1/per_relation.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else 0


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else 0


def load_manifest(path: Path | None) -> dict[str, dict]:
    if not path:
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["statement_id"]: row for row in csv.DictReader(handle)}


def summarize_run(run_dir: Path, manifest: dict[str, dict]) -> tuple[dict, dict]:
    calls = read_jsonl(run_dir / "calls.jsonl")
    outputs = []
    for path in run_dir.glob("*.jsonl"):
        if path.name == "calls.jsonl":
            continue
        outputs.extend(read_jsonl(path))

    errors = [call for call in calls if call.get("error")]
    truncated = [call for call in calls if call.get("done_reason") == "length"]
    no_response = [
        record for record in outputs
        if (record.get("coref_text_llm") or record.get("llm_text") or "")
        .strip().lower().startswith("no response")
    ]
    empty = [
        record for record in outputs
        if not (record.get("coref_text_llm") or record.get("llm_text") or "").strip()
    ]

    covered = {record.get("statement_id") for record in outputs if record.get("statement_id")}
    summary = {
        "run": run_dir.name,
        "statements_total": len(manifest) if manifest else "",
        "statements_covered": len(covered),
        "coverage": round(len(covered) / len(manifest), 3) if manifest else "",
        "pages_written": len(outputs),
        "calls": len(calls),
        "call_errors": len(errors),
        "truncated_length": len(truncated),
        "no_response": len(no_response),
        "empty_outputs": len(empty),
        "mean_prompt_tokens": mean([c.get("prompt_tokens") for c in calls]),
        "mean_generated_tokens": mean([c.get("generated_tokens") for c in calls]),
        "mean_seconds": mean([c.get("seconds") for c in calls]),
        "median_seconds": median([c.get("seconds") for c in calls]),
        "total_seconds": round(sum(c.get("seconds") or 0 for c in calls), 1),
    }

    per_relation = defaultdict(lambda: {"total": 0, "covered": set(), "outputs": 0})
    for statement_id, row in manifest.items():
        per_relation[row["relation"]]["total"] += 1
    for record in outputs:
        relation = record.get("relation") or "unknown"
        per_relation[relation]["outputs"] += 1
        if record.get("statement_id"):
            per_relation[relation]["covered"].add(record["statement_id"])

    relation_rows = []
    for relation in sorted(per_relation):
        entry = per_relation[relation]
        relation_rows.append({
            "run": run_dir.name,
            "relation": relation,
            "statements_total": entry["total"],
            "statements_covered": len(entry["covered"]),
            "coverage": round(len(entry["covered"]) / entry["total"], 3) if entry["total"] else "",
            "output_records": entry["outputs"],
        })
    return summary, relation_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir")
    ap.add_argument("--manifest", default=None, help="subset manifest.csv for coverage")
    ap.add_argument("--out", default=None, help="summary CSV (default: RESULTS_DIR/summary.csv)")
    ap.add_argument("--per-relation-out", default=None,
                    help="per-relation CSV (default: RESULTS_DIR/per_relation.csv)")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    manifest = load_manifest(Path(args.manifest) if args.manifest else None)

    runs = sorted(
        path for path in results_dir.iterdir()
        if path.is_dir()
        and not path.name.startswith("_")
        and ((path / "calls.jsonl").exists() or (path / "run_config.json").exists())
    )
    if not runs:
        raise SystemExit(f"no run directories found under {results_dir}")

    summaries = []
    relation_rows = []
    for run_dir in runs:
        summary, per_relation = summarize_run(run_dir, manifest)
        summaries.append(summary)
        relation_rows.extend(per_relation)

    out_path = Path(args.out) if args.out else results_dir / "summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    per_relation_path = (
        Path(args.per_relation_out) if args.per_relation_out else results_dir / "per_relation.csv"
    )
    with per_relation_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(relation_rows[0]))
        writer.writeheader()
        writer.writerows(relation_rows)

    columns = ["run", "statements_covered", "coverage", "pages_written", "calls",
               "call_errors", "truncated_length", "no_response", "mean_generated_tokens",
               "mean_seconds", "total_seconds"]
    print(" | ".join(columns))
    for summary in summaries:
        print(" | ".join(str(summary[column]) for column in columns))
    print(f"\nwrote {out_path}")
    print(f"wrote {per_relation_path}")


if __name__ == "__main__":
    main()
