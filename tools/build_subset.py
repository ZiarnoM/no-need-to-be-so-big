#!/usr/bin/env python3
"""Rebuild the filtered N-Triples subset from a committed manifest.

This does not re-sample anything: it copies exactly the statements listed in
``manifest.csv`` out of the prepared benchmark file. Use it on a fresh machine
so the experiment uses the frozen sample even if the sampler is changed later.

Usage:
  python tools/build_subset.py \
      --input data/input/Favel_train_reified.nt \
      --manifest experiments/subset_v1/manifest.csv \
      --output data/input/favel_train_subset_v1.nt
"""
from __future__ import annotations

import argparse
import csv

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

TRUTH = URIRef("http://swc2017.aksw.org/hasTruthValue")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="prepared N-Triples file")
    ap.add_argument("--manifest", required=True, help="manifest.csv from make_subset.py")
    ap.add_argument("--output", required=True, help="filtered N-Triples subset")
    args = ap.parse_args()

    with open(args.manifest, newline="", encoding="utf-8") as handle:
        statements = [row["statement"] for row in csv.DictReader(handle)]

    graph = Graph()
    graph.parse(args.input, format="nt")
    out = Graph()
    for statement in statements:
        node = URIRef(statement)
        for predicate, obj in graph.predicate_objects(node):
            out.add((node, predicate, obj))
    out.serialize(args.output, format="nt", encoding="utf-8")

    true_count = 0
    for statement in set(out.subjects(RDF.type, RDF.Statement)):
        value = out.value(statement, TRUTH)
        if value is not None and str(value) == "1.0":
            true_count += 1
    print(f"wrote {args.output}: {len(statements)} manifest rows, {true_count} true statements")


if __name__ == "__main__":
    main()
