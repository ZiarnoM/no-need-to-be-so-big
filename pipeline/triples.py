#!/usr/bin/env python3
"""ShallKnow steps 4-5: triple extraction from the coreference-resolved text,
and one small RDF graph per statement.

Input is one extraction run dir written by ``pipeline/extractor.py`` (one JSONL
per page with ``coref_text_llm``). For every useful page (not "No Response"):

  1. split the paragraph into sentences (spaCy);
  2. primary extraction: REBEL on every sentence -> triples whose predicates
     are Wikidata properties (S, used for G*);
  3. if the primary step gives fewer than theta = 2/3 * #sentences triples,
     secondary extraction: spaCy NER + the upstream LLM triple prompt
     (S', used for G+); the LLM is a CLI option, so it can be ablated
     separately from the simplification model;
  4. entity linking: surface form -> Wikidata QID (claim entities first,
     then the English Wikipedia title with redirects), predicate label ->
     Wikidata property by exact English label, otherwise a shallow IRI.

Outputs in ``<run_dir>/triples`` (or ``--out``):

  triples.jsonl        one row per extracted triple, with provenance
  pages.jsonl          per-page stats (sentences, theta, secondary trigger, NER)
  graphs/<stmt>.nt     the small graph of one statement (S u S' of its pages)
  S_primary.nt         union of primary triples   (G* = G u S)
  S_secondary.nt       union of secondary triples (G+ = G u S')
  S_all.nt             union of both              (G** = G u S u S')
  graph_stats.csv      per statement: size, and whether the claim's subject and
                       object are connected in its small graph
  extraction_config.json

Differences from the paper (report them):
  * Relik is not used, only REBEL (Relik needs its own server/GPU budget);
  * entity linking is a Wikipedia-title lookup instead of mGENRE;
  * no domain/range filter and no dedup against Wikidata yet (needs G).

Example:

  python pipeline/triples.py results/subset_v1/deepseek-r1_14b \\
      --manifest experiments/subset_v1/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import LLMQuery  # noqa: E402

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
HEADERS = {
    "User-Agent": "no-need-to-be-so-big/0.3 (university project; "
                  "https://github.com/ZiarnoM/no-need-to-be-so-big)"
}
WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
SHALLOW_ENTITY = "http://dice-research.org/entity/"
SHALLOW_PROP = "http://dice-research.org/P-"
REBEL_MODEL = "Babelscape/rebel-large"
# Number-like NER types are not entities a path-based checker can use.
NER_SKIP = {"CARDINAL", "ORDINAL", "PERCENT", "QUANTITY", "MONEY", "DATE", "TIME"}
BOOKKEEPING = {"calls.jsonl"}

# Upstream ShallKnow triple prompt (Prompts/Readme.md), verbatim apart from the
# two placeholders being filled with Python formatting.
TRIPLE_PROMPT = """[INST]
Your task is to extract knowledge triples from the text.

A knowledge triple has the form:
(1) subject, (2) predicate, (3) object.

Use ONLY the entities from the provided list as subjects and objects.
Do NOT invent, modify, or infer entities that are not in the list.
Predicates must be short relational phrases taken directly from the text.

-- Example ---
Text: Audi AG is a German automobile manufacturer owned by Volkswagen Group and headquartered in Ingolstadt.
Entities: ["Audi", "German", "automobile manufacturer", "luxury vehicle", "Volkswagen Group", "Ingolstadt", "Bavaria"]

Valid Output:(json)
[
  {{"subject": "Audi", "predicate": "country", "object": "German"}},
  {{"subject": "Audi", "predicate": "owned by", "object": "Volkswagen Group"}},
  {{"subject": "Audi", "predicate": "headquarters location", "object": "Ingolstadt"}}
]

--- Example Ends ---

--- Your Task ---
Extract all knowledge triples from the following text: {claim}

Use ONLY these entities as subjects and objects: {entities}

Output requirements:
- Output MUST be a valid JSON list.
- NO explanations, NO reasoning, NO commentary.
- Do NOT generate new entities or alter existing ones.
- Output must be strictly machine-readable JSON.
[/INST]"""

session = requests.Session()
session.headers.update(HEADERS)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_no_response(text: str) -> bool:
    return text.strip().lower().startswith("no response")


def norm(text: str) -> str:
    """Case/space/punctuation-insensitive key for matching surface forms."""
    text = text.replace("_", " ").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slug(text: str) -> str:
    text = re.sub(r"\s+", "_", text.strip())
    return quote(text, safe="_-()'.,")


def title_variants(title: str) -> set[str]:
    """Names a coreference-resolved text may use for a Wikipedia title."""
    name = title.replace("_", " ")
    variants = {norm(name)}
    base = re.sub(r"\s*\([^)]*\)\s*$", "", name)  # "Veeram (2014 film)" -> "Veeram"
    if base:
        variants.add(norm(base))
    return {variant for variant in variants if variant}


MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
          "november|december")
LITERAL_RE = re.compile(
    rf"^(c\.\s*)?\d{{1,4}}s?$"                       # 1938, 1930s
    rf"|^\d{{1,2}}\s+({MONTHS})\s+\d{{3,4}}$"           # 7 March 1938
    rf"|^({MONTHS})(\s+\d{{1,2}},)?\s+\d{{3,4}}$"       # March 7, 1938 / March 1938
    rf"|^[\d.,\s%$€£-]+$",                           # other bare numbers
    re.IGNORECASE)


def is_literal(surface: str) -> bool:
    """Years, dates and numbers stay literals (as in Wikidata), not graph nodes."""
    return bool(LITERAL_RE.match(surface.strip()))


def nt_term(value: str) -> str:
    if value.startswith('"'):
        return value
    return "<" + value.replace(">", "%3E").replace(" ", "_") + ">"


def nt_literal(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def api_get(url: str, params: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        try:
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    return {}


# --------------------------------------------------------------------------- #
# linking (cached)
# --------------------------------------------------------------------------- #
class Linker:
    """Surface form -> Wikidata QID, relation label -> Wikidata property.

    Everything is cached in one JSON file shared by all runs, so every model is
    linked with the same lookups.
    """

    def __init__(self, cache_path: Path, offline: bool = False):
        self.cache_path = cache_path
        self.offline = offline
        self.cache = {"titles": {}, "properties": {}}
        if cache_path.exists():
            self.cache.update(json.loads(cache_path.read_text(encoding="utf-8")))
        self.dirty = False

    def save(self) -> None:
        if self.dirty:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0, sort_keys=True),
                           encoding="utf-8")
            tmp.replace(self.cache_path)
            self.dirty = False

    # Wikipedia title -> QID ------------------------------------------------ #
    def prefetch_titles(self, titles) -> None:
        """Resolve many titles in batches of 50 (redirects followed)."""
        todo = sorted({t.replace("_", " ").strip() for t in titles if t and t.strip()}
                      - self.cache["titles"].keys())
        todo = [t for t in todo if len(t) < 250 and "|" not in t]
        if self.offline or not todo:
            return
        for start in range(0, len(todo), 50):
            batch = todo[start:start + 50]
            data = api_get(WIKIPEDIA_API, {
                "action": "query", "titles": "|".join(batch), "redirects": 1,
                "prop": "pageprops", "ppprop": "wikibase_item|disambiguation",
                "format": "json", "formatversion": 2,
            })
            query = data.get("query", {})
            mapping = {t: t for t in batch}
            for kind in ("normalized", "redirects"):
                for item in query.get(kind, []):
                    for original, target in mapping.items():
                        if target == item["from"]:
                            mapping[original] = item["to"]
            pages = {page.get("title"): page for page in query.get("pages", [])}
            for original in batch:
                page = pages.get(mapping[original], {})
                props = page.get("pageprops", {})
                qid = None
                if not page.get("missing") and "disambiguation" not in props:
                    qid = props.get("wikibase_item")
                self.cache["titles"][original] = qid
            self.dirty = True
        self.save()

    def title_qid(self, title: str) -> str | None:
        key = title.replace("_", " ").strip()
        if key not in self.cache["titles"]:
            self.prefetch_titles([key])
        return self.cache["titles"].get(key)

    def surface_qid(self, surface: str) -> str | None:
        qid = self.title_qid(surface)
        if qid is None and surface[:1].islower():
            qid = self.title_qid(surface[:1].upper() + surface[1:])
        return qid

    # relation label -> property -------------------------------------------- #
    def property_id(self, label: str) -> str | None:
        key = norm(label)
        if not key:
            return None
        if key in self.cache["properties"]:
            return self.cache["properties"][key]
        pid = None
        if not self.offline:
            data = api_get(WIKIDATA_API, {
                "action": "wbsearchentities", "search": label, "type": "property",
                "language": "en", "limit": 10, "format": "json",
            })
            # Exact label first. Aliases only for phrases of 2+ words: one-word
            # aliases are too generic ("from" -> start time, "features" -> depicts).
            hits = data.get("search", [])
            for hit in hits:
                if norm(hit.get("label", "")) == key:
                    pid = hit["id"]
                    break
            if pid is None and len(key.split()) >= 2:
                for hit in hits:
                    match = hit.get("match", {})
                    if match.get("type") == "alias" and norm(match.get("text", "")) == key:
                        pid = hit["id"]
                        break
        self.cache["properties"][key] = pid
        self.dirty = True
        return pid


# --------------------------------------------------------------------------- #
# extraction models
# --------------------------------------------------------------------------- #
def load_spacy():
    import spacy
    return spacy.load("en_core_web_sm")


class Rebel:
    def __init__(self, device: str, batch_size: int, num_beams: int, num_return: int):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(REBEL_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(REBEL_MODEL).to(device).eval()
        self.batch_size = batch_size
        self.gen = {"max_length": 256, "length_penalty": 0.0,
                    "num_beams": num_beams, "num_return_sequences": num_return}

    @staticmethod
    def parse(text: str) -> list[dict]:
        """Decoder output -> triples (from the REBEL model card)."""
        triplets = []
        subject, relation, object_ = "", "", ""
        current = "x"
        text = text.strip().replace("<s>", "").replace("<pad>", "").replace("</s>", "")
        for token in text.split():
            if token == "<triplet>":
                current = "t"
                if relation:
                    triplets.append({"head": subject.strip(), "type": relation.strip(),
                                     "tail": object_.strip()})
                    relation = ""
                subject = ""
            elif token == "<subj>":
                current = "s"
                if relation:
                    triplets.append({"head": subject.strip(), "type": relation.strip(),
                                     "tail": object_.strip()})
                object_ = ""
            elif token == "<obj>":
                current = "o"
                relation = ""
            elif current == "t":
                subject += " " + token
            elif current == "s":
                object_ += " " + token
            elif current == "o":
                relation += " " + token
        if subject and relation and object_:
            triplets.append({"head": subject.strip(), "type": relation.strip(),
                             "tail": object_.strip()})
        return triplets

    def extract(self, sentences: list[str]) -> list[list[dict]]:
        """One list of (deduplicated) triples per input sentence."""
        results: list[list[dict]] = []
        per = self.gen["num_return_sequences"]
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start:start + self.batch_size]
            inputs = self.tokenizer(batch, max_length=256, padding=True, truncation=True,
                                    return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                generated = self.model.generate(**inputs, **self.gen)
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=False)
            for index in range(len(batch)):
                seen, triples = set(), []
                for text in decoded[index * per:(index + 1) * per]:
                    for triple in self.parse(text):
                        key = (triple["head"], triple["type"], triple["tail"])
                        if all(key) and key not in seen:
                            seen.add(key)
                            triples.append(triple)
                results.append(triples)
        return results


class SecondaryExtractor:
    """spaCy NER + LLM triple prompt, with an on-disk response cache."""

    def __init__(self, model: str, cache_path: Path, max_output_tokens: int, num_ctx: int,
                 think: str):
        self.model = model
        self.llm = LLMQuery(max_output_tokens=max_output_tokens, think=think, num_ctx=num_ctx)
        self.cache_path = cache_path
        self.cache = {row["key"]: row for row in read_jsonl(cache_path)}

    def call(self, paragraph: str, entities: list[str]) -> dict:
        prompt = TRIPLE_PROMPT.format(claim=paragraph,
                                      entities=json.dumps(entities, ensure_ascii=False))
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]
        result = self.llm.generate(prompt, self.model)
        row = {
            "key": key, "model": self.model, "text": result["text"],
            "error": result["error"], "seconds": result["seconds"],
            "prompt_tokens": result["prompt_tokens"],
            "generated_tokens": result["generated_tokens"],
            "done_reason": result["done_reason"],
        }
        if not result["error"]:
            self.cache[key] = row
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    @staticmethod
    def parse(text: str, entities: list[str]) -> list[dict]:
        # Read every flat {...} object instead of one JSON list: models often echo
        # the prompt (whose entity list is also in brackets) or stop before "]".
        items = []
        for match in re.finditer(r"\{[^{}]*\}", text):
            try:
                item = json.loads(match.group(0))
            except ValueError:
                continue
            if isinstance(item, dict) and {"subject", "predicate", "object"} <= item.keys():
                items.append(item)
        allowed = {norm(entity): entity for entity in entities}
        triples, seen = [], set()
        for item in items:
            subject = str(item.get("subject") or "").strip()
            predicate = str(item.get("predicate") or "").strip()
            object_ = str(item.get("object") or "").strip()
            # The prompt allows only listed entities; drop anything else.
            if not predicate or norm(subject) not in allowed or norm(object_) not in allowed:
                continue
            if norm(subject) == norm(object_):
                continue
            key = (norm(subject), norm(predicate), norm(object_))
            if key not in seen:
                seen.add(key)
                triples.append({"head": allowed[norm(subject)], "type": predicate,
                                "tail": allowed[norm(object_)]})
        return triples


# --------------------------------------------------------------------------- #
# run-dir input
# --------------------------------------------------------------------------- #
def load_records(run_dir: Path) -> list[dict]:
    records = []
    for path in sorted(run_dir.glob("*.jsonl")):
        if path.name in BOOKKEEPING:
            continue
        records.extend(read_jsonl(path))
    records = [r for r in records if "page_title" in r and "statement_id" in r]
    records.sort(key=lambda r: (r.get("statement_id", ""), r.get("id", 0)))
    return records


def load_manifest(path: Path | None) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["statement_id"]: row for row in csv.DictReader(handle)}


def claim_entities(record: dict, manifest: dict[str, dict]) -> dict:
    """Subject/object titles and the property of a record's statement."""
    row = manifest.get(record["statement_id"])
    if row:
        return {"subject": row["subj_title"], "object": row["obj_title"],
                "predicate": row["predicate"]}
    return {"subject": None, "object": None, "predicate": None}


# --------------------------------------------------------------------------- #
# graph helpers
# --------------------------------------------------------------------------- #
def shortest_path(edges: list[tuple[str, str]], source: str, target: str, cap: int = 6):
    """Undirected BFS distance, or None."""
    if source == target:
        return 0
    adjacency = defaultdict(set)
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    if source not in adjacency or target not in adjacency:
        return None
    seen, queue = {source}, deque([(source, 0)])
    while queue:
        node, distance = queue.popleft()
        if distance >= cap:
            continue
        for neighbour in adjacency[node]:
            if neighbour == target:
                return distance + 1
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append((neighbour, distance + 1))
    return None


def write_nt(path: Path, triples) -> None:
    lines = sorted({f"{nt_term(s)} {nt_term(p)} {nt_term(o)} ." for s, p, o in triples})
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ShallKnow triple extraction and small graphs.")
    parser.add_argument("run_dir", help="output dir of pipeline/extractor.py for one model")
    parser.add_argument("--out", default=None, help="default: <run_dir>/triples")
    parser.add_argument("--manifest", default="experiments/subset_v1/manifest.csv",
                        help="subset manifest (subject/object titles and property per statement)")
    parser.add_argument("--secondary-model", default=None,
                        help="Ollama model for secondary extraction; default: the run's model; "
                             "'none' disables the secondary step")
    parser.add_argument("--theta-ratio", type=float, default=2 / 3,
                        help="secondary step runs if #primary < ratio * #sentences (paper: 2/3)")
    parser.add_argument("--no-primary", action="store_true", help="skip REBEL")
    parser.add_argument("--link-cache", default="data/cache/entity_links.json")
    parser.add_argument("--llm-cache", default=None,
                        help="secondary LLM response cache; default: <out>/llm_cache.jsonl")
    parser.add_argument("--device", default="auto", help="REBEL device: auto, cuda, cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--num-return", type=int, default=3,
                        help="REBEL sequences per sentence (model card default 3)")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--think", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--limit", type=int, default=None, help="only the first N useful pages")
    parser.add_argument("--offline", action="store_true",
                        help="no Wikipedia/Wikidata lookups (cache only)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else run_dir / "triples"
    (out / "graphs").mkdir(parents=True, exist_ok=True)

    records = load_records(run_dir)
    manifest = load_manifest(Path(args.manifest) if args.manifest else None)
    if not records:
        sys.exit(f"no page records in {run_dir}")
    run_model = records[0].get("model")
    secondary_model = args.secondary_model or run_model
    if secondary_model and secondary_model.lower() == "none":
        secondary_model = None

    useful = []
    for record in records:
        text = record.get("coref_text_llm") or record.get("llm_text") or ""
        if text.strip() and not is_no_response(text):
            useful.append((record, text.strip()))
    if args.limit:
        useful = useful[: args.limit]
    print(f"{len(records)} page records, {len(useful)} useful; "
          f"run model={run_model}, secondary model={secondary_model or 'off'}")

    linker = Linker(Path(args.link_cache), offline=args.offline)
    nlp = load_spacy()
    rebel = None if args.no_primary else Rebel(args.device, args.batch_size,
                                                 args.num_beams, args.num_return)
    secondary = None
    if secondary_model:
        secondary = SecondaryExtractor(
            secondary_model, Path(args.llm_cache) if args.llm_cache else out / "llm_cache.jsonl",
            args.max_output_tokens, args.num_ctx, args.think)

    # Claim entities first, so every name variant links to the benchmark's entity.
    claim_titles = set()
    for record, _ in useful:
        claim = claim_entities(record, manifest)
        claim_titles.update(t for t in (claim["subject"], claim["object"]) if t)
    linker.prefetch_titles(claim_titles)

    triple_rows, page_rows = [], []
    started = time.perf_counter()
    for index, (record, text) in enumerate(useful, start=1):
        claim = claim_entities(record, manifest)
        aliases: dict[str, str] = {}  # normalized name -> QID of a claim entity
        for title in (claim["subject"], claim["object"]):
            qid = linker.title_qid(title) if title else None
            if qid:
                for variant in title_variants(title):
                    aliases[variant] = qid

        doc = nlp(text)
        sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
        theta = args.theta_ratio * len(sentences)

        primary = []
        if rebel and sentences:
            for sentence, triples in zip(sentences, rebel.extract(sentences)):
                for triple in triples:
                    primary.append({**triple, "stage": "primary", "sentence": sentence})

        ner = []
        for ent in doc.ents:
            if ent.label_ not in NER_SKIP and ent.text.strip() not in ner:
                ner.append(ent.text.strip())
        # NER can miss a claim entity; add it if its name (or the name without a
        # "(disambiguator)") occurs in the text. Same rule for true and false claims.
        lowered = f" {norm(text)} "
        ner_keys = {norm(e) for e in ner}
        for title in (claim["subject"], claim["object"]):
            if not title:
                continue
            full = title.replace("_", " ")
            base = re.sub(r"\s*\([^)]*\)\s*$", "", full)
            for name in (full, base):
                if f" {norm(name)} " in lowered:
                    if norm(name) not in ner_keys:
                        ner.append(name)
                        ner_keys.add(norm(name))
                    break

        triggered = secondary is not None and len(primary) < theta and len(ner) >= 2
        secondary_rows, llm_info = [], {}
        if triggered:
            response = secondary.call(text, ner)
            llm_info = {"llm_seconds": response["seconds"], "llm_error": response["error"],
                        "llm_done_reason": response["done_reason"]}
            for triple in secondary.parse(response["text"] or "", ner):
                secondary_rows.append({**triple, "stage": "secondary", "sentence": None})

        surfaces = {t["head"] for t in primary + secondary_rows} | \
                   {t["tail"] for t in primary + secondary_rows}
        linker.prefetch_titles(s for s in surfaces
                               if norm(s) not in aliases and not is_literal(s))

        for triple in primary + secondary_rows:
            row = {
                "statement_id": record["statement_id"],
                "statement": record.get("statement"),
                "page_title": record["page_title"],
                "page_type": record.get("page_type"),
                "model": run_model,
                "secondary_model": secondary_model if triple["stage"] == "secondary" else None,
                "stage": triple["stage"],
                "subject_text": triple["head"],
                "predicate_text": triple["type"],
                "object_text": triple["tail"],
                "sentence": triple["sentence"],
            }
            if is_literal(triple["head"]):
                continue  # a number/date cannot be a subject
            for side, surface in (("subject", triple["head"]), ("object", triple["tail"])):
                if side == "object" and is_literal(surface):
                    row["object_qid"] = None
                    row["object_iri"] = nt_literal(surface)  # N-Triples literal term
                    continue
                qid = aliases.get(norm(surface)) or linker.surface_qid(surface)
                row[f"{side}_qid"] = qid
                row[f"{side}_iri"] = WD + qid if qid else SHALLOW_ENTITY + slug(surface)
            pid = linker.property_id(triple["type"])
            row["predicate_pid"] = pid
            row["predicate_iri"] = WDT + pid if pid else SHALLOW_PROP + slug(norm(triple["type"]))
            row["schema_aligned"] = pid is not None
            triple_rows.append(row)

        page_rows.append({
            "statement_id": record["statement_id"],
            "page_title": record["page_title"],
            "page_type": record.get("page_type"),
            "sentences": len(sentences),
            "theta": round(theta, 3),
            "primary": len(primary),
            "secondary_triggered": triggered,
            "secondary": len(secondary_rows),
            "ner_entities": ner,
            **llm_info,
        })
        linker.save()
        elapsed = time.perf_counter() - started
        print(f"[{index}/{len(useful)}] {record['page_title']}: {len(sentences)} sent, "
              f"primary {len(primary)}, secondary "
              f"{len(secondary_rows) if triggered else '-'} | {elapsed:.0f}s", flush=True)

    linker.save()
    write_jsonl(out / "triples.jsonl", triple_rows)
    write_jsonl(out / "pages.jsonl", page_rows)

    # ---------------- graphs ------------------------------------------------ #
    def spo(row):
        return row["subject_iri"], row["predicate_iri"], row["object_iri"]

    valid = [row for row in triple_rows if row["subject_iri"] != row["object_iri"]]
    write_nt(out / "S_primary.nt", [spo(r) for r in valid if r["stage"] == "primary"])
    write_nt(out / "S_secondary.nt", [spo(r) for r in valid if r["stage"] == "secondary"])
    write_nt(out / "S_all.nt", [spo(r) for r in valid])

    by_statement = defaultdict(list)
    for row in valid:
        by_statement[row["statement_id"]].append(row)
    statement_ids = sorted({record["statement_id"] for record in records} | set(manifest))
    stats = []
    for statement_id in statement_ids:
        rows = by_statement.get(statement_id, [])
        triples = sorted({spo(r) for r in rows})
        if rows:
            write_nt(out / "graphs" / f"{statement_id}.nt", triples)
        claim = manifest.get(statement_id, {})
        s_qid = linker.title_qid(claim["subj_title"]) if claim.get("subj_title") else None
        o_qid = linker.title_qid(claim["obj_title"]) if claim.get("obj_title") else None
        s_iri = WD + s_qid if s_qid else None
        o_iri = WD + o_qid if o_qid else None
        p_iri = WDT + claim["predicate"] if claim.get("predicate") else None
        entity_triples = [t for t in triples if not t[2].startswith('"')]
        nodes = {s for s, _, _ in entity_triples} | {o for _, _, o in entity_triples}
        edges = [(s, o) for s, _, o in entity_triples]
        distance = shortest_path(edges, s_iri, o_iri) if s_iri and o_iri else None
        stats.append({
            "statement_id": statement_id,
            "relation": claim.get("relation"),
            "triples": len(triples),
            "primary": len({spo(r) for r in rows if r["stage"] == "primary"}),
            "secondary": len({spo(r) for r in rows if r["stage"] == "secondary"}),
            "schema_aligned": len({spo(r) for r in rows if r["schema_aligned"]}),
            "literal_objects": len(triples) - len(entity_triples),
            "nodes": len(nodes),
            "linked_nodes": sum(1 for n in nodes if n.startswith(WD)),
            "subject_in_graph": s_iri in nodes if s_iri else None,
            "object_in_graph": o_iri in nodes if o_iri else None,
            "claim_triple": (s_iri, p_iri, o_iri) in set(triples) if s_iri and o_iri else None,
            "claim_pair_edge": distance == 1,
            "claim_path_length": distance,
        })
    with (out / "graph_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0].keys()) if stats else ["statement_id"])
        writer.writeheader()
        writer.writerows(stats)

    config = {
        "run_dir": str(run_dir), "run_model": run_model, "secondary_model": secondary_model,
        "manifest": args.manifest, "primary": None if args.no_primary else REBEL_MODEL,
        "rebel": {"num_beams": args.num_beams, "num_return": args.num_return},
        "theta_ratio": args.theta_ratio, "max_output_tokens": args.max_output_tokens,
        "num_ctx": args.num_ctx, "think": args.think, "limit": args.limit,
        "pages_useful": len(useful), "triples": len(triple_rows),
        "git_commit": git_commit(), "finished_utc": utc_now(),
    }
    (out / "extraction_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    connected = sum(1 for s in stats if s["claim_path_length"] is not None)
    direct = sum(1 for s in stats if s["claim_triple"])
    print(f"done: {len(triple_rows)} triples "
          f"({sum(r['stage'] == 'primary' for r in triple_rows)} primary, "
          f"{sum(r['stage'] == 'secondary' for r in triple_rows)} secondary), "
          f"{len(by_statement)} statement graphs; claim triple found {direct}/{len(stats)}, "
          f"subject-object connected {connected}/{len(stats)} -> {out}")


if __name__ == "__main__":
    main()
