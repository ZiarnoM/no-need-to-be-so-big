#!/usr/bin/env python3
"""Build a fair, reproducible, stratified subset of TRUE reified statements.

Sampling rules (fixed before any model is run):
  1. only clean, fully mapped true statements whose two articles exist;
  2. equal allocation per relation (predicate);
  3. within a relation, both evidence values (object mentioned / not mentioned
     in the subject article) are represented proportionally;
  4. within each evidence group, candidates are spread over article-size
     tertiles, so the subset is not all short or all long articles;
  5. by default no subject is reused, so one entity cannot dominate;
  6. all choices use a fixed seed and a deterministic candidate order.

Outputs:
  * a filtered N-Triples file that the extractor can read directly;
  * a manifest CSV (commit this);
  * a balance report comparing the subset with the full frame (commit this).

Usage:
  python tools/make_subset.py \
      --input data/input/Favel_train_reified.nt \
      --candidates experiments/subset_v1/candidates.csv \
      --output data/input/favel_train_subset_v1.nt \
      --per-relation 3 --seed 42 \
      --manifest experiments/subset_v1/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

SIZE_BINS = 3


def read_candidates(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key in ("subj_len", "obj_len", "subj_links", "obj_links", "evidence", "mapped"):
                row[key] = int(row[key] or 0)
            row["fetch_error"] = (row.get("fetch_error") or "").strip()
            row["size"] = max(row["subj_len"], row["obj_len"])
            rows.append(row)
    rows.sort(key=lambda r: r["statement"])
    return rows


def is_usable(row: dict) -> bool:
    return (
        row["mapped"] == 1
        and not row["fetch_error"]
        and row["subj_len"] > 0
        and row["obj_len"] > 0
        and row["subject_uri"] != row["object_uri"]
    )


def assign_size_bins(rows: list[dict]) -> None:
    """Rank-based tertiles: equal number of candidates per size bin."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["size"], rows[i]["statement"]))
    for rank, index in enumerate(order):
        rows[index]["size_bin"] = min(SIZE_BINS - 1, rank * SIZE_BINS // len(rows))


def allocate_bins(k: int, rng: random.Random) -> list[int]:
    """Distribute k picks over the size tertiles as evenly as possible."""
    if k <= 0:
        return [0] * SIZE_BINS
    if k < SIZE_BINS:
        bins = rng.sample(range(SIZE_BINS), k)
        return [1 if b in bins else 0 for b in range(SIZE_BINS)]
    base, remainder = divmod(k, SIZE_BINS)
    allocation = [base] * SIZE_BINS
    for b in range(remainder):
        allocation[b] += 1
    return allocation


def spread_slots(allocation: list[int]) -> list[int]:
    """Order slots so picks alternate across size bins (0, 2, 1, 0, 1, ...)."""
    order = []
    remaining = list(allocation)
    preferred = [0, 2, 1] + [b for b in range(SIZE_BINS) if b not in (0, 1, 2)]
    while any(remaining):
        for bin_id in preferred:
            if remaining[bin_id] > 0:
                order.append(bin_id)
                remaining[bin_id] -= 1
    return order


def evidence_target(k: int, relation_rows: list[dict]) -> int:
    """How many of the k picks should have evidence, to match the frame rate."""
    if k <= 0 or not relation_rows:
        return 0
    rate = sum(row["evidence"] for row in relation_rows) / len(relation_rows)
    return max(0, min(k, round(k * rate)))


def pick(group: list[dict], count: int, rng: random.Random,
         used_subjects: set[str], used_pairs: set[tuple[str, str]],
         unique_subjects: bool) -> list[dict]:
    """Pick up to `count` candidates from one evidence group."""
    if count <= 0:
        return []
    bucket = list(group)
    rng.shuffle(bucket)
    picked: list[dict] = []
    for row in bucket:
        if len(picked) >= count:
            break
        if unique_subjects and row["subject_uri"] in used_subjects:
            continue
        pair = (row["subject_uri"], row["object_uri"])
        if pair in used_pairs:
            continue
        picked.append(row)
        used_subjects.add(row["subject_uri"])
        used_pairs.add(pair)
    return picked


def select(rows: list[dict], k: int, seed: int, unique_subjects: bool):
    usable = [row for row in rows if is_usable(row)]
    by_relation: dict[str, list[dict]] = defaultdict(list)
    for row in usable:
        by_relation[row["relation"]].append(row)

    selected: list[dict] = []
    used_subjects: set[str] = set()
    used_pairs: set[tuple[str, str]] = set()

    for relation in sorted(by_relation):
        candidates = sorted(by_relation[relation], key=lambda r: r["statement"])
        assign_size_bins(candidates)
        rng = random.Random(f"{seed}:{relation}")

        allocation = allocate_bins(k, rng)
        slots = spread_slots(allocation)
        target_with_ev = evidence_target(k, candidates)
        with_slots = [0] * SIZE_BINS
        for slot_index, bin_id in enumerate(slots):
            if slot_index < target_with_ev:
                with_slots[bin_id] += 1

        chosen: list[dict] = []
        for bin_id, count in enumerate(allocation):
            if count <= 0:
                continue
            group = [r for r in candidates if r["size_bin"] == bin_id]
            no_ev = [r for r in group if r["evidence"] == 0]
            with_ev = [r for r in group if r["evidence"] == 1]
            k_with = min(with_slots[bin_id], count, len(with_ev))
            k_no = min(count - k_with, len(no_ev))
            # If one side ran out, fill the remainder from the other side.
            remaining = count - k_with - k_no
            if remaining > 0:
                extra = min(remaining, len(with_ev) - k_with)
                k_with += extra
                remaining = count - k_with - k_no
            if remaining > 0:
                k_no += min(remaining, len(no_ev) - k_no)

            chosen += pick(no_ev, k_no, rng, used_subjects, used_pairs, unique_subjects)
            chosen += pick(with_ev, k_with, rng, used_subjects, used_pairs, unique_subjects)

        chosen.sort(key=lambda r: r["statement"])
        selected.extend(chosen)

        if len(chosen) < k:
            print(f"warning: {relation}: selected {len(chosen)}/{k} "
                  f"(constraints or small frame)")

    return selected, by_relation


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="prepared N-Triples file")
    ap.add_argument("--candidates", required=True, help="candidates CSV from wiki_meta.py")
    ap.add_argument("--output", required=True, help="filtered N-Triples subset")
    ap.add_argument("--manifest", required=True, help="manifest CSV")
    ap.add_argument("--balance", default=None, help="balance report CSV (default: next to manifest)")
    ap.add_argument("--per-relation", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-subject-reuse", action="store_true",
                    help="allow the same subject in more than one selected statement")
    args = ap.parse_args()

    rows = read_candidates(args.candidates)
    frame = [row for row in rows if is_usable(row)]
    selected, by_relation = select(
        rows, args.per_relation, args.seed, unique_subjects=not args.allow_subject_reuse
    )

    selected_uris = [row["statement"] for row in selected]
    selected_set = set(selected_uris)

    # Write the filtered N-Triples: keep every triple of the selected statements.
    graph = Graph()
    graph.parse(args.input, format="nt")
    out = Graph()
    for uri in selected_uris:
        node = URIRef(uri)
        for pred, obj in graph.predicate_objects(node):
            out.add((node, pred, obj))
    out.serialize(args.output, format="nt", encoding="utf-8")

    input_sha = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "statement", "statement_id", "subject_uri", "predicate", "relation",
        "object_uri", "subj_title", "obj_title", "size", "size_bin", "evidence",
        "subj_len", "obj_len", "subj_links", "obj_links",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(selected, key=lambda r: (r["relation"], r["statement"])):
            writer.writerow({key: row[key] for key in fields})

    config_path = manifest.with_name("selection_config.json")
    config_path.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": args.input,
        "input_sha256": input_sha,
        "candidates": args.candidates,
        "output": args.output,
        "seed": args.seed,
        "per_relation": args.per_relation,
        "size_bins": SIZE_BINS,
        "unique_subjects": not args.allow_subject_reuse,
        "frame_size": len(frame),
        "selected": len(selected),
        "selected_by_relation": dict(sorted(Counter(r["relation"] for r in selected).items())),
    }, indent=2), encoding="utf-8")

    balance_path = Path(args.balance) if args.balance else manifest.with_name("balance_report.csv")

    # Balance report: subset vs the usable frame, per relation and overall.
    report_rows = []
    for relation in sorted(by_relation) + ["ALL"]:
        if relation == "ALL":
            frame_rel = frame
            selected_rel = selected
        else:
            frame_rel = [row for row in frame if row["relation"] == relation]
            selected_rel = [row for row in selected if row["relation"] == relation]
        frame_links = [r["subj_links"] + r["obj_links"] for r in frame_rel]
        selected_links = [r["subj_links"] + r["obj_links"] for r in selected_rel]
        report_rows.append({
            "relation": relation,
            "frame_n": len(frame_rel),
            "selected_n": len(selected_rel),
            "frame_evidence_rate": round(sum(r["evidence"] for r in frame_rel) / len(frame_rel), 3) if frame_rel else 0,
            "selected_evidence_rate": round(sum(r["evidence"] for r in selected_rel) / len(selected_rel), 3) if selected_rel else 0,
            "frame_median_size": median([r["size"] for r in frame_rel]),
            "selected_median_size": median([r["size"] for r in selected_rel]),
            "frame_median_links": median(frame_links),
            "selected_median_links": median(selected_links),
            "selected_size_bins": ",".join(
                f"{b}:{sum(1 for r in selected_rel if r['size_bin'] == b)}" for b in range(SIZE_BINS)
            ),
        })
    with balance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)

    # Sanity checks on the written subset.
    check = Graph()
    check.parse(args.output, format="nt")
    true_count = 0
    truth = URIRef("http://swc2017.aksw.org/hasTruthValue")
    for stmt in set(check.subjects(RDF.type, RDF.Statement)):
        value = check.value(stmt, truth)
        if value is not None and str(value) == "1.0":
            true_count += 1

    print(f"\nselected {len(selected)} statements from {len(rows)} true candidates "
          f"({len(frame)} usable)")
    print(f"subset file: {args.output} ({true_count} true statements)")
    print(f"manifest:    {manifest}")
    print(f"config:      {config_path}")
    print(f"balance:     {balance_path}")
    print(f"input sha256: {input_sha}")
    for relation in sorted(by_relation):
        chosen = sum(1 for r in selected if r["relation"] == relation)
        print(f"  {relation:45} {chosen}/{args.per_relation}")


if __name__ == "__main__":
    main()
