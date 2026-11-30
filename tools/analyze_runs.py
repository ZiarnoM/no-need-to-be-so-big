#!/usr/bin/env python3
"""Compare extractor runs using *useful* coverage instead of raw output count.

Raw ``coverage`` in ``summary.csv`` counts a statement as covered even if every
page returned "No Response". This tool reports, per model:

  * useful pages and useful statements (>= 1 non-"No Response" output);
  * answer rates split by entity vs linked page;
  * errors, truncation and latency from ``calls.jsonl``;
  * per-relation useful coverage;
  * a per-statement table for pairwise diffs between models.

It also writes ``analysis_models.csv``, ``analysis_per_relation.csv`` and
``analysis_statements.csv`` next to the runs.

Usage:
  python tools/analyze_runs.py results/subset_v1 \
      --manifest experiments/subset_v1/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def is_no_response(text: str) -> bool:
    return text.strip().lower().startswith("no response")


def text_of(record: dict) -> str:
    return record.get("coref_text_llm") or record.get("llm_text") or ""


def mean(values):
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 3) if values else 0


def median(values):
    values = [value for value in values if value is not None]
    return round(statistics.median(values), 3) if values else 0


def load_manifest(path: Path | None) -> dict[str, dict]:
    if not path:
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["statement_id"]: row for row in csv.DictReader(handle)}


def analyze_run(run_dir: Path, manifest: dict[str, dict]) -> tuple[dict, list, list]:
    model = run_dir.name
    calls = read_jsonl(run_dir / "calls.jsonl")
    outputs = []
    for path in run_dir.glob("*.jsonl"):
        if path.name != "calls.jsonl":
            outputs.extend(read_jsonl(path))

    errors = [call for call in calls if call.get("error")]

    # calls.jsonl is append-only: an error that was fixed on a later resume still
    # has its old error row. Count only errors whose (title, entity_pair) has no
    # output record in the current results.
    output_keys = {(record.get("page_title"), record.get("entity_pair")) for record in outputs}
    error_keys = {(call.get("page_title"), call.get("entity_pair")) for call in errors}
    unresolved_keys = error_keys - output_keys
    unresolved_by_page = Counter()
    seen_unresolved = set()
    for call in errors:
        key = (call.get("page_title"), call.get("entity_pair"))
        if key in unresolved_keys and key not in seen_unresolved:
            unresolved_by_page[call.get("page_type", "unknown")] += 1
            seen_unresolved.add(key)
    truncated_outputs = sum(1 for record in outputs if record.get("done_reason") == "length")

    page_stats = defaultdict(lambda: {"records": 0, "useful": 0, "no_response": 0, "empty": 0})
    useful_statements: set[str] = set()
    statements_with_output: set[str] = set()
    by_statement = defaultdict(lambda: {"pages": 0, "useful_pages": 0})

    for record in outputs:
        text = text_of(record)
        if not text.strip():
            kind = "empty"
        elif is_no_response(text):
            kind = "no_response"
        else:
            kind = "useful"

        page_type = record.get("page_type", "unknown")
        page_stats[page_type]["records"] += 1
        page_stats[page_type][kind] += 1

        statement = record.get("statement_id")
        statements_with_output.add(statement)
        by_statement[statement]["pages"] += 1
        if kind == "useful":
            useful_statements.add(statement)
            by_statement[statement]["useful_pages"] += 1

    total_statements = len(manifest) if manifest else len(statements_with_output)
    entity = page_stats["entity"]
    linked = page_stats["linked"]
    summary = {
        "model": model,
        "statements_total": total_statements,
        "statements_with_output": len(statements_with_output),
        "useful_statements": len(useful_statements),
        "useful_coverage": round(len(useful_statements) / total_statements, 3) if total_statements else 0,
        "pages_written": len(outputs),
        "useful_pages": sum(stats["useful"] for stats in page_stats.values()),
        "no_response": sum(stats["no_response"] for stats in page_stats.values()),
        "empty_outputs": sum(stats["empty"] for stats in page_stats.values()),
        "calls": len(calls),
        "call_errors": len(errors),
        "unresolved_error_pages": len(unresolved_keys),
        "error_entity_pages": unresolved_by_page.get("entity", 0),
        "error_linked_pages": unresolved_by_page.get("linked", 0),
        "truncated_length": truncated_outputs,
        "entity_records": entity["records"],
        "entity_useful": entity["useful"],
        "entity_answer_rate": round(entity["useful"] / entity["records"], 3) if entity["records"] else 0,
        "entity_attempted": entity["records"] + unresolved_by_page.get("entity", 0),
        "entity_effective_answer_rate": round(
            entity["useful"] / (entity["records"] + unresolved_by_page.get("entity", 0)), 3
        ) if (entity["records"] + unresolved_by_page.get("entity", 0)) else 0,
        "linked_records": linked["records"],
        "linked_useful": linked["useful"],
        "linked_answer_rate": round(linked["useful"] / linked["records"], 3) if linked["records"] else 0,
        "linked_attempted": linked["records"] + unresolved_by_page.get("linked", 0),
        "linked_effective_answer_rate": round(
            linked["useful"] / (linked["records"] + unresolved_by_page.get("linked", 0)), 3
        ) if (linked["records"] + unresolved_by_page.get("linked", 0)) else 0,
        "mean_generated_tokens": mean([record.get("generated_tokens") for record in outputs]),
        "mean_seconds": mean([record.get("llm_seconds") for record in outputs]),
        "median_seconds": median([record.get("llm_seconds") for record in outputs]),
        "total_seconds": round(sum(record.get("llm_seconds") or 0 for record in outputs), 1),
    }

    relations = defaultdict(lambda: {"total": 0, "covered": 0})
    for statement_id, row in manifest.items():
        relations[row["relation"]]["total"] += 1
        if statement_id in useful_statements:
            relations[row["relation"]]["covered"] += 1
    relation_rows = []
    for relation in sorted(relations):
        entry = relations[relation]
        relation_rows.append({
            "model": model,
            "relation": relation,
            "statements_total": entry["total"],
            "useful_statements": entry["covered"],
            "useful_coverage": round(entry["covered"] / entry["total"], 3) if entry["total"] else 0,
        })

    statement_rows = []
    for statement_id, row in manifest.items():
        stats = by_statement.get(statement_id, {"pages": 0, "useful_pages": 0})
        statement_rows.append({
            "model": model,
            "statement_id": statement_id,
            "relation": row["relation"],
            "subject": row.get("subj_title", ""),
            "object": row.get("obj_title", ""),
            "pages": stats["pages"],
            "useful_pages": stats["useful_pages"],
            "has_useful": int(statement_id in useful_statements),
        })

    return summary, relation_rows, statement_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir", help="directory containing one subdirectory per model")
    ap.add_argument("--manifest", default=None, help="subset manifest.csv (for statement totals)")
    ap.add_argument("--baseline", default=None,
                    help="model directory name used for pairwise overlap (default: first run)")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    manifest = load_manifest(Path(args.manifest) if args.manifest else None)
    runs = sorted(
        path for path in results_dir.iterdir()
        if path.is_dir() and not path.name.startswith("_") and (path / "calls.jsonl").exists()
    )
    if not runs:
        raise SystemExit(f"no run directories with calls.jsonl under {results_dir}")

    summaries, relation_rows, statement_rows = [], [], []
    for run_dir in runs:
        summary, relations, statements = analyze_run(run_dir, manifest)
        summaries.append(summary)
        relation_rows.extend(relations)
        statement_rows.extend(statements)

    write_csv(results_dir / "analysis_models.csv", summaries)
    write_csv(results_dir / "analysis_per_relation.csv", relation_rows)
    write_csv(results_dir / "analysis_statements.csv", statement_rows)

    columns = [
        "model", "useful_statements", "useful_coverage", "useful_pages", "no_response",
        "empty_outputs", "unresolved_error_pages", "truncated_length", "entity_answer_rate",
        "linked_answer_rate", "mean_seconds", "total_seconds",
    ]
    print(" | ".join(columns))
    for summary in summaries:
        print(" | ".join(str(summary[column]) for column in columns))

    print("\nper-relation useful coverage:")
    for summary in summaries:
        rows = [row for row in relation_rows if row["model"] == summary["model"]]
        print(f"  {summary['model']}: " + ", ".join(
            f"{row['relation'][:20]} {row['useful_statements']}/{row['statements_total']}"
            for row in rows
        ))

    if len(summaries) > 1 and manifest:
        reference = args.baseline or summaries[0]["model"]
        if reference not in {summary["model"] for summary in summaries}:
            raise SystemExit(f"baseline {reference!r} is not one of the runs")
        reference_covered = {
            row["statement_id"] for row in statement_rows
            if row["model"] == reference and row["has_useful"]
        }
        print(f"\nuseful-statement overlap vs {reference}:")
        for summary in summaries:
            if summary["model"] == reference:
                continue
            covered = {
                row["statement_id"] for row in statement_rows
                if row["model"] == summary["model"] and row["has_useful"]
            }
            print(f"  {summary['model']}: both {len(reference_covered & covered)}, "
                  f"only {reference} {len(reference_covered - covered)}, "
                  f"only {summary['model']} {len(covered - reference_covered)}")

    print(f"\nwrote {results_dir / 'analysis_models.csv'}")
    print(f"wrote {results_dir / 'analysis_per_relation.csv'}")
    print(f"wrote {results_dir / 'analysis_statements.csv'}")


if __name__ == "__main__":
    main()
