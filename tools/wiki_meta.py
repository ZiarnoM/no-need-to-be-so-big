#!/usr/bin/env python3
"""Collect Wikipedia metadata for the statements of a prepared benchmark file.

The script walks every clean TRUE statement in the prepared N-Triples file,
fetches the English Wikipedia articles of the subject and the object (text and
outgoing links) and writes one row per statement to a CSV.  The fetched pages
are stored in a shared on-disk cache, so the subset sampler and the extractor
later read exactly the same text for every model.

The metadata is only used to build a fair, stratified subset; no LLM is called.

Usage:
  python tools/wiki_meta.py \
      --input data/input/Favel_train_reified.nt \
      --cache data/cache/wiki_subset_v1 \
      --out experiments/subset_v1/candidates.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

TRUTH = URIRef("http://swc2017.aksw.org/hasTruthValue")
DBR = "http://dbpedia.org/resource/"
WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
STMT = "http://swc2017.aksw.org/task2/dataset/"

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "no-need-to-be-so-big/0.2 (university project; "
                  "https://github.com/ZiarnoM/no-need-to-be-so-big)"
}

# Readable names for the FAVEL-DS properties (fallback: the P-id itself).
RELATIONS = {
    "P6": "head of government",
    "P19": "place of birth",
    "P20": "place of death",
    "P57": "director",
    "P131": "located in the administrative territorial entity",
    "P161": "cast member",
    "P162": "producer",
    "P166": "award received",
    "P272": "production company",
    "P1416": "affiliation",
    "P2578": "is the study of",
}

session = requests.Session()
session.headers.update(HEADERS)


def api_get(params, tries=5):
    for i in range(tries):
        time.sleep(0.2)
        try:
            r = session.get(WIKIPEDIA_API, params={"format": "json", **params}, timeout=60)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, retry {i + 1}/{tries}", file=sys.stderr)
        except (requests.RequestException, ValueError) as exc:
            print(f"  {exc!r}, retry {i + 1}/{tries}", file=sys.stderr)
        time.sleep(2 ** i)
    raise RuntimeError(f"Wikipedia API call failed: {params.get('titles')}")


def cache_path(cache_dir: Path, title: str) -> Path:
    return cache_dir / (hashlib.sha1(title.encode("utf-8")).hexdigest() + ".json")


def fetch_page(cache_dir: Path, title: str, link_cap: int) -> dict:
    """Return {title, text, links} for a page, using the shared cache."""
    path = cache_path(cache_dir, title)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # corrupted cache entry -> refetch

    params = {
        "action": "query",
        "prop": "extracts|links",
        "explaintext": 1,
        "redirects": 1,
        "pllimit": "max",
        "titles": title,
    }
    text = None
    links: list[str] = []
    final_title = title
    while True:
        data = api_get(params)
        query = data.get("query", {})
        pages = query.get("pages", {})
        page = next(iter(pages.values()), {})
        if "missing" in page:
            result = {"title": title, "final_title": title, "text": "", "links": [], "missing": True}
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            return result

        if text is None:
            text = page.get("extract", "")
            final_title = page.get("title", title)
        links.extend(item.get("title", "") for item in page.get("links", []))

        cont = data.get("continue", {})
        if cont.get("plcontinue") and len(links) < link_cap:
            params["plcontinue"] = cont["plcontinue"]
        else:
            break

    links = [link for link in links if link][:link_cap]
    result = {
        "title": title,
        "final_title": final_title,
        "text": text or "",
        "links": links,
        "missing": False,
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def short(uri, *prefixes):
    value = str(uri)
    for prefix in prefixes:
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


def title_from_uri(uri) -> str:
    return short(uri, DBR, WD)


def title_variants(title: str) -> set[str]:
    """Name variants used to check whether one entity is mentioned in a text."""
    text = title.replace("_", " ")
    variants = {
        text,
        re.sub(r"\s*\(.*\)$", "", text),  # "Gela (river)" -> "Gela"
        text.split(",")[0],               # "Princeton, New Jersey" -> "Princeton"
    }
    return {v.strip() for v in variants if len(v.strip()) > 2}


def mentions(text: str, title: str) -> bool:
    lowered = text.lower()
    return any(v.lower() in lowered for v in title_variants(title))


def load_true_statements(path: str):
    """Yield (stmt, subject, predicate, object) for clean true statements."""
    graph = Graph()
    graph.parse(path, format="nt")
    for stmt in graph.subjects(RDF.type, RDF.Statement):
        subjects = list(graph.objects(stmt, RDF.subject))
        predicates = list(graph.objects(stmt, RDF.predicate))
        objects = list(graph.objects(stmt, RDF.object))
        truths = list(graph.objects(stmt, TRUTH))
        if not (len(subjects) == len(predicates) == len(objects) == len(truths) == 1):
            continue
        try:
            if float(truths[0]) != 1.0:
                continue
        except (TypeError, ValueError):
            continue
        yield stmt, subjects[0], predicates[0], objects[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="prepared N-Triples file")
    ap.add_argument("--cache", required=True, help="directory for cached Wikipedia pages")
    ap.add_argument("--out", required=True, help="candidates CSV")
    ap.add_argument("--link-cap", type=int, default=50,
                    help="fetch at most this many links per page (must be >= the extractor's --max-links)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N statements (smoke test)")
    args = ap.parse_args()

    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    statements = list(load_true_statements(args.input))
    if args.limit:
        statements = statements[: args.limit]

    fields = [
        "statement", "statement_id", "subject_uri", "object_uri", "predicate", "relation",
        "subj_title", "obj_title", "mapped", "subj_len", "obj_len", "subj_links", "obj_links",
        "evidence", "fetch_error",
    ]
    rows = []
    started = time.time()
    for index, (stmt, subject, predicate, obj) in enumerate(statements, start=1):
        subj_title = title_from_uri(subject)
        obj_title = title_from_uri(obj)
        pred_id = short(predicate, WDT)
        mapped = str(subject).startswith(DBR) and str(obj).startswith(DBR)

        subj_text = obj_text = ""
        subj_links = obj_links = 0
        fetch_error = ""
        if mapped:
            try:
                subj_page = fetch_page(cache_dir, subj_title, args.link_cap)
                obj_page = fetch_page(cache_dir, obj_title, args.link_cap)
                subj_text = subj_page.get("text", "")
                obj_text = obj_page.get("text", "")
                subj_links = len(subj_page.get("links", []))
                obj_links = len(obj_page.get("links", []))
            except Exception as exc:  # keep going; the sampler will drop this row
                fetch_error = repr(exc)

        evidence = bool(subj_text) and mentions(subj_text, obj_title)
        rows.append({
            "statement": str(stmt),
            "statement_id": short(stmt, STMT),
            "subject_uri": str(subject),
            "object_uri": str(obj),
            "predicate": pred_id,
            "relation": RELATIONS.get(pred_id, pred_id),
            "subj_title": subj_title,
            "obj_title": obj_title,
            "mapped": int(mapped),
            "subj_len": len(subj_text),
            "obj_len": len(obj_text),
            "subj_links": subj_links,
            "obj_links": obj_links,
            "evidence": int(evidence),
            "fetch_error": fetch_error,
        })

        if index % 25 == 0 or index == len(statements):
            elapsed = time.time() - started
            print(f"[{index}/{len(statements)}] {elapsed:.0f}s  "
                  f"{(index / elapsed if elapsed else 0):.2f} statements/s", flush=True)

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mapped_rows = [r for r in rows if r["mapped"]]
    usable = [r for r in mapped_rows if not r["fetch_error"] and r["subj_len"] and r["obj_len"]]
    print(f"\n{len(rows)} true statements, {len(mapped_rows)} fully mapped, {len(usable)} with both articles")
    print("wrote", out_path)
    print("cache", cache_dir)


if __name__ == "__main__":
    main()
