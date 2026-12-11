#!/usr/bin/env python3
"""Build the reference graph G: a local Wikidata subgraph around the subset.

The paper appends shallow knowledge to the whole Wikidata dump. Path-based fact
checkers only look at short paths between a claim's subject and object, so a
neighbourhood is enough:

  seeds    = subjects/objects of all statements in the manifest(s)
             + every Wikidata entity in the extracted triples (--triples), so a
               shallow triple that touches a new node can still reach G
  hop 1    = all wdt: edges out of every seed, and up to --in-limit edges into it
  induced  = edges between the 1-hop neighbours of the claim entities, so paths
             s - x - y - o of length 3 exist (skip with --no-induced)

Only entity-to-entity edges (wd:Q... wdt:P... wd:Q...) are kept: literals carry
no paths. The claim triple (s, p, o) of every statement is removed, otherwise a
true statement is trivially "found"; --drop-pair-edges removes every edge between
s and o (any predicate, both directions) for a stricter setting.

Build G once, after the triple extraction of ALL models, and pass all their
triples.jsonl files: every model is then compared on the same G.

  python tools/build_kg.py \\
      --manifest experiments/subset_v1/manifest.csv \\
      --triples results/subset_v1/*/triples/triples.jsonl \\
      --out data/kg/subset_v1

Every SPARQL response is cached in --sparql-cache, so a rebuild is offline and
gives the same file. Outputs: G.nt, claims.csv, claims_removed.nt, kg_config.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from triples import HEADERS, Linker  # noqa: E402

SPARQL = "https://query.wikidata.org/sparql"
WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
FILTERS = (f'FILTER(STRSTARTS(STR(?p), "{WDT}")) '
           f'FILTER(STRSTARTS(STR(?o), "{WD}Q")) FILTER(STRSTARTS(STR(?s), "{WD}Q"))')


class Sparql:
    def __init__(self, cache_dir: Path, offline: bool, pause: float):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.pause = pause
        self.session = requests.Session()
        self.session.headers.update({**HEADERS, "Accept": "application/sparql-results+json"})
        self.fetched = 0
        self.cached = 0

    def rows(self, query: str) -> list[tuple[str, str, str]]:
        key = hashlib.sha256(query.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.cached += 1
            return [tuple(row) for row in json.loads(path.read_text(encoding="utf-8"))]
        if self.offline:
            raise SystemExit(f"--offline but query not cached: {query[:120]}...")
        bindings = None
        for attempt in range(6):
            try:
                if attempt:
                    print(f"    retry {attempt}: {query[:90]}...", flush=True)
                response = self.session.post(SPARQL, data={"query": query}, timeout=90)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == 5:
                        response.raise_for_status()
                    retry_after = response.headers.get("Retry-After", "")
                    time.sleep(int(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
                    continue
                response.raise_for_status()
                bindings = response.json()["results"]["bindings"]
                break
            except (requests.RequestException, ValueError):
                if attempt == 5:
                    raise
                time.sleep(2 ** (attempt + 1))
        rows = sorted({(b["s"]["value"], b["p"]["value"], b["o"]["value"]) for b in bindings})
        path.write_text(json.dumps(rows), encoding="utf-8")
        self.fetched += 1
        time.sleep(self.pause)
        return rows


def values(qids) -> str:
    return " ".join(f"wd:{qid}" for qid in qids)


def out_edges(sparql: Sparql, qids: list[str], batch: int) -> set[tuple[str, str, str]]:
    edges = set()
    for start in range(0, len(qids), batch):
        chunk = qids[start:start + batch]
        query = f"SELECT ?s ?p ?o WHERE {{ VALUES ?s {{ {values(chunk)} }} ?s ?p ?o . {FILTERS} }}"
        edges.update(sparql.rows(query))
    return edges


def in_edges(sparql: Sparql, qid: str, limit: int) -> set[tuple[str, str, str]]:
    # One query per entity so a hub (e.g. United States) is capped on its own.
    # Joining through wikibase:directClaim uses the (p, o) index; a FILTER on ?p
    # would scan every incoming edge of a hub and time out.
    query = (f"SELECT ?s ?p ?o WHERE {{ VALUES ?o {{ wd:{qid} }} "
             f"?prop wikibase:directClaim ?p . ?s ?p ?o . "
             f'FILTER(STRSTARTS(STR(?s), "{WD}Q")) }} LIMIT {limit}')
    return set(sparql.rows(query))


def qid_of(iri: str) -> str:
    return iri.rsplit("/", 1)[-1]


def load_claims(manifests: list[Path], linker: Linker) -> list[dict]:
    rows = []
    for manifest in manifests:
        with manifest.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    linker.prefetch_titles([r["subj_title"] for r in rows] + [r["obj_title"] for r in rows])
    claims = []
    for row in rows:
        claims.append({
            "statement_id": row["statement_id"],
            "relation": row.get("relation"),
            "predicate": row["predicate"],
            "truth": float(row.get("truth") or 1.0),
            "subject_title": row["subj_title"],
            "object_title": row["obj_title"],
            "subject_qid": linker.title_qid(row["subj_title"]),
            "object_qid": linker.title_qid(row["obj_title"]),
        })
    return claims


def triples_qids(paths: list[Path]) -> set[str]:
    qids = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for side in ("subject_qid", "object_qid"):
                    if row.get(side):
                        qids.add(row[side])
    return qids


def main() -> None:
    parser = argparse.ArgumentParser(description="Wikidata subgraph G around the subset.")
    parser.add_argument("--manifest", nargs="+", default=["experiments/subset_v1/manifest.csv"],
                        help="manifest CSV(s); an optional 'truth' column marks false statements")
    parser.add_argument("--triples", nargs="*", default=[],
                        help="triples.jsonl of every model run (their entities become seeds)")
    parser.add_argument("--out", default="data/kg/subset_v1")
    parser.add_argument("--in-limit", type=int, default=200, help="max incoming edges per seed")
    parser.add_argument("--batch", type=int, default=50, help="entities per out-edge query")
    parser.add_argument("--no-induced", action="store_true",
                        help="skip edges between neighbours (no length-3 paths)")
    parser.add_argument("--drop-pair-edges", action="store_true",
                        help="remove every edge between a claim's subject and object")
    parser.add_argument("--link-cache", default="data/cache/entity_links.json")
    parser.add_argument("--sparql-cache", default="data/cache/wdqs")
    parser.add_argument("--offline", action="store_true", help="cached responses only")
    parser.add_argument("--pause", type=float, default=0.2, help="seconds between live queries")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    linker = Linker(Path(args.link_cache), offline=args.offline)
    sparql = Sparql(Path(args.sparql_cache), args.offline, args.pause)

    claims = load_claims([Path(m) for m in args.manifest], linker)
    unlinked = [c["statement_id"] for c in claims if not (c["subject_qid"] and c["object_qid"])]
    claim_qids = sorted({c[k] for c in claims for k in ("subject_qid", "object_qid") if c[k]})
    shallow_qids = triples_qids([Path(p) for p in args.triples])
    seeds = sorted(set(claim_qids) | shallow_qids)
    print(f"{len(claims)} statements ({len(unlinked)} not linked), {len(claim_qids)} claim "
          f"entities, {len(shallow_qids)} entities from {len(args.triples)} triples files "
          f"-> {len(seeds)} seeds")

    started = time.perf_counter()
    edges = out_edges(sparql, seeds, args.batch)
    print(f"hop 1 out: {len(edges)} edges ({time.perf_counter() - started:.0f}s)")
    for index, qid in enumerate(seeds, start=1):
        edges |= in_edges(sparql, qid, args.in_limit)
        if index % 100 == 0 or index == len(seeds):
            print(f"hop 1 in: {index}/{len(seeds)} seeds, {len(edges)} edges "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)

    if not args.no_induced:
        claim_set = {WD + q for q in claim_qids}
        neighbours = set()
        for s, _, o in edges:
            if s in claim_set:
                neighbours.add(o)
            if o in claim_set:
                neighbours.add(s)
        neighbours -= claim_set
        keep = neighbours | claim_set
        neighbour_qids = sorted(qid_of(n) for n in neighbours)
        before = len(edges)
        for start in range(0, len(neighbour_qids), args.batch):
            chunk = neighbour_qids[start:start + args.batch]
            edges |= {e for e in out_edges(sparql, chunk, args.batch) if e[2] in keep}
            done = min(start + args.batch, len(neighbour_qids))
            if (start // args.batch) % 20 == 0 or done == len(neighbour_qids):
                print(f"induced: {done}/{len(neighbour_qids)} neighbours, "
                      f"+{len(edges) - before} edges ({time.perf_counter() - started:.0f}s)",
                      flush=True)

    # Remove what is being checked.
    removed = set()
    for claim in claims:
        if not (claim["subject_qid"] and claim["object_qid"]):
            continue
        s, o = WD + claim["subject_qid"], WD + claim["object_qid"]
        target = (s, WDT + claim["predicate"], o)
        claim["claim_in_wikidata"] = target in edges
        pair = {e for e in edges if (e[0], e[2]) in ((s, o), (o, s))}
        claim["pair_edges_in_wikidata"] = len(pair)
        removed |= pair if args.drop_pair_edges else ({target} & edges)
    edges -= removed

    lines = sorted(f"<{s}> <{p}> <{o}> ." for s, p, o in edges)
    (out / "G.nt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "claims_removed.nt").write_text(
        "".join(f"<{s}> <{p}> <{o}> .\n" for s, p, o in sorted(removed)), encoding="utf-8")
    with (out / "claims.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(claims[0].keys()))
        writer.writeheader()
        writer.writerows(claims)

    nodes = {s for s, _, _ in edges} | {o for _, _, o in edges}
    config = {
        "manifests": args.manifest, "triples": sorted(args.triples),
        "seeds": len(seeds), "claim_entities": len(claim_qids), "shallow_entities": len(shallow_qids),
        "in_limit": args.in_limit, "induced": not args.no_induced,
        "drop_pair_edges": args.drop_pair_edges,
        "edges": len(edges), "nodes": len(nodes),
        "predicates": len({p for _, p, _ in edges}),
        "claims_in_wikidata": sum(1 for c in claims if c.get("claim_in_wikidata")),
        "claims_removed": len(removed), "unlinked_statements": unlinked,
        "g_sha256": hashlib.sha256((out / "G.nt").read_bytes()).hexdigest(),
        "sparql_fetched": sparql.fetched, "sparql_cached": sparql.cached,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "kg_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    linker.save()
    print(f"G: {len(edges)} edges, {len(nodes)} nodes, {config['predicates']} predicates; "
          f"{config['claims_in_wikidata']}/{len(claims)} claim triples were in Wikidata, "
          f"{len(removed)} edges removed -> {out / 'G.nt'}")


if __name__ == "__main__":
    main()
