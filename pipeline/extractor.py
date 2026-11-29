#!/usr/bin/env python3
"""Entity-centric paragraph simplification (ShallKnow), experiment-ready.

This is the upstream extractor with the changes needed for a reproducible
model comparison:

  * input file, output dir, statement limit and linked-page cap from the CLI;
  * resumable bookkeeping files kept inside the output dir;
  * deterministic statement order (always sorted);
  * a shared Wikipedia page cache (``--wiki-cache``) so every model sees the
    same text, plus ``--download-only`` to fill the cache without an LLM;
  * structured per-page output and a per-call ``calls.jsonl``;
  * Ollama generation options (temperature/num_predict/think) and timeouts;
  * lazy loading of Maverick, and coreference can be disabled with ``--no-coref``.

This is the experiment harness, kept separate from the frozen original in
``shallknow/``. The extraction recipe is unchanged; see ``pipeline/README.md``
for the list of harness-only and behaviour-affecting differences.

Run from the repo root, e.g.:

  python pipeline/extractor.py deepseek-r1:14b \
      --input data/input/favel_train_subset_v1.nt \
      --output-dir results/subset_v1/deepseek-r1_14b \
      --wiki-cache data/cache/wiki_subset_v1 --max-links 3
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from llm_client import LLMQuery

TRUTH = URIRef("http://swc2017.aksw.org/hasTruthValue")
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {
    "User-Agent": "no-need-to-be-so-big/0.3 (university project; "
                  "https://github.com/ZiarnoM/no-need-to-be-so-big)"
}
WIKI_LINK_CAP = int(os.environ.get("WIKI_LINK_CAP", "50"))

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
session.headers.update(WIKI_HEADERS)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False)
        handle.write("\n")


def normalize_filename(filename: str) -> str:
    filename = re.sub(r'[\\/:"*?<>|]', "_", filename)
    return filename.replace("_", " ").strip().lower()


def sanitize_title(title: str) -> str:
    """Portable output filename, preserving case and underscores."""
    return re.sub(r'[\\/:*?"<>|]', "_", title).strip() or "page"


def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# run context
# --------------------------------------------------------------------------- #
class RunContext:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.input_file = args.input
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(args.wiki_cache) if args.wiki_cache else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.processed_titles_file = self.output_dir / "processed_titles.txt"
        self.processed_files_file = self.output_dir / "processed_files.txt"
        self.processed_hashes_file = self.output_dir / "processed_hashes.txt"
        self.last_id_file = self.output_dir / "last_id.txt"
        self.error_log_file = self.output_dir / "content_fetch_error_titles.txt"
        self.log_file = self.output_dir / "wikipedia_processor.log"
        self.calls_file = self.output_dir / "calls.jsonl"
        self.config_file = self.output_dir / "run_config.json"

        self.input_sha256 = sha256_file(self.input_file)
        self.started_utc = utc_now()
        self._coref_model = None
        self.llm: LLMQuery | None = None


def write_run_config(ctx: RunContext, model: str | None, finished: bool = False) -> None:
    config = {
        "model": model,
        "input": str(ctx.input_file),
        "input_sha256": ctx.input_sha256,
        "output_dir": str(ctx.output_dir),
        "wiki_cache": str(ctx.cache_dir) if ctx.cache_dir else None,
        "max_links": ctx.args.max_links,
        "link_cap": WIKI_LINK_CAP,
        "limit": ctx.args.limit,
        "max_output_tokens": ctx.args.max_output_tokens,
        "num_ctx": ctx.args.num_ctx,
        "keep_alive": os.environ.get("LLM_KEEP_ALIVE", "10m"),
        "think": ctx.args.think,
        "no_coref": ctx.args.no_coref,
        "coref_device": os.environ.get("COREF_DEVICE", "auto"),
        "git_commit": git_commit(),
        "started_utc": ctx.started_utc,
        "updated_utc": utc_now(),
    }
    if finished:
        config["finished_utc"] = utc_now()
    ctx.config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# RDF input
# --------------------------------------------------------------------------- #
def load_statements(input_file: str) -> list[tuple[str, str, str, str]]:
    """Return (statement, subject, predicate, object) for clean TRUE statements."""
    graph = Graph()
    graph.parse(input_file, format="nt")
    rows = []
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
        rows.append((str(stmt), str(subjects[0]), str(predicates[0]), str(objects[0])))
    return sorted(rows, key=lambda row: (row[1], row[2], row[3]))


# --------------------------------------------------------------------------- #
# Wikipedia (cached)
# --------------------------------------------------------------------------- #
def wiki_cache_path(cache_dir: Path, title: str) -> Path:
    return cache_dir / (hashlib.sha1(title.encode("utf-8")).hexdigest() + ".json")


def wikipedia_api_get(params: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        time.sleep(0.2)
        try:
            response = session.get(WIKIPEDIA_API, params={"format": "json", **params}, timeout=60)
            if response.status_code == 200:
                return response.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Wikipedia API call failed for {params.get('titles')}")


def fetch_wikipedia_live(title: str) -> dict:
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
        data = wikipedia_api_get(params)
        query = data.get("query", {})
        page = next(iter(query.get("pages", {}).values()), {})
        if "missing" in page:
            return {"title": title, "final_title": title, "text": "", "links": [], "missing": True}
        if text is None:
            text = page.get("extract", "")
            final_title = page.get("title", title)
        links.extend(item.get("title", "") for item in page.get("links", []))
        cont = data.get("continue", {})
        if cont.get("plcontinue") and len(links) < WIKI_LINK_CAP:
            params["plcontinue"] = cont["plcontinue"]
        else:
            break
    return {
        "title": title,
        "final_title": final_title,
        "text": text or "",
        "links": [link for link in links if link][:WIKI_LINK_CAP],
        "missing": False,
        "fetched_utc": utc_now(),
    }


def fetch_wikipedia_content(title: str, cache_dir: Path | None = None) -> tuple[str, list[str]]:
    """Return (text, links) from the shared cache, fetching and storing on miss."""
    if cache_dir:
        path = wiki_cache_path(cache_dir, title)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return data.get("text", ""), data.get("links", [])
            except (OSError, ValueError):
                pass
    data = fetch_wikipedia_live(title)
    if cache_dir:
        path = wiki_cache_path(cache_dir, title)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data.get("text", ""), data.get("links", [])


# --------------------------------------------------------------------------- #
# text cleaning and bookkeeping
# --------------------------------------------------------------------------- #
def clean_text(text: str) -> str:
    text = text.encode("utf-8").decode("utf-8")
    text = html.unescape(text)
    text = re.sub(r'={2,}.*?={2,}', '', text)
    text = re.sub(r'\[\[.*?\|(.*?)\]\]', r'\1', text)
    text = re.sub(r'\[\[(.*?)\]\]', r'\1', text)
    text = re.sub(r'<ref.*?>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\{\{.*?\}\}', '', text)
    text = text.replace("\\", "").replace("'", "").replace('"', "")
    text = re.sub(r'\(\s*[^()]*[^\x00-\x7F]+[^()]*\s*\)', '', text)
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'(?<!\n)\n(?!\n)', '\n\n', text)
    return text


def load_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def load_processed_titles(path: Path) -> set[tuple[str, str]]:
    out = set()
    for line in load_lines(path):
        parts = line.strip().split(" | ")
        if len(parts) == 2:
            out.add((parts[0], parts[1]))
    return out


def save_processed_title(path: Path, title: str, entity_pair: str) -> None:
    if (title, entity_pair) not in load_processed_titles(path):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{title} | {entity_pair}\n")


def load_processed_files(path: Path) -> set[tuple[str, str]]:
    out = set()
    for line in load_lines(path):
        parts = line.strip().split(" | ")
        if len(parts) == 2:
            out.add((parts[0], parts[1]))
    return out


def save_processed_file(path: Path, file_path: str, entity_pair: str) -> None:
    if (file_path, entity_pair) not in load_processed_files(path):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{file_path} | {entity_pair}\n")


def load_processed_hashes(path: Path) -> set[str]:
    return set(load_lines(path))


def save_processed_hash(path: Path, hash_value: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(hash_value + "\n")


def load_last_id(path: Path) -> int:
    if path.exists():
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except ValueError:
            return 1
    return 1


def save_last_id(path: Path, last_id: int) -> None:
    path.write_text(str(last_id), encoding="utf-8")


# --------------------------------------------------------------------------- #
# coreference (lazy imports so --download-only does not need torch)
# --------------------------------------------------------------------------- #
def get_coref_model(ctx: RunContext):
    if ctx._coref_model is None:
        import torch
        from maverick import Maverick

        device = os.environ.get("COREF_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"loading Maverick on {device}", flush=True)
        ctx._coref_model = Maverick(
            hf_name_or_path="sapienzanlp/maverick-mes-ontonotes", device=device
        )
    return ctx._coref_model


def resolve_coreferences(ctx: RunContext, text: str, title: str, use_maverick: bool):
    try:
        if use_maverick:
            return get_coref_model(ctx).predict(text)
        import spacy

        nlp = spacy.load("en_core_web_sm")
        nlp.add_pipe("fastcoref")
        return nlp(text)._.resolved_text
    except Exception:
        logging.exception("coreference failed for %s", title)
        with ctx.error_log_file.open("a", encoding="utf-8") as handle:
            handle.write(title + "\n")
        return None


def generate_resolved_text(model_output: dict) -> str:
    tokens = model_output.get("tokens", [])
    resolved_tokens = tokens.copy()
    replacement_map = {}
    for cluster in model_output.get("clusters_token_offsets", []):
        if len(cluster) < 2:
            continue
        antecedent_start, antecedent_end = cluster[0]
        antecedent = " ".join(tokens[antecedent_start:antecedent_end + 1])
        for start, end in cluster[1:]:
            replacement_map[(start, end)] = antecedent
    for (start, end), antecedent in sorted(replacement_map.items(), key=lambda item: item[0][0]):
        for i in range(start, end + 1):
            resolved_tokens[i] = None
        resolved_tokens[start] = antecedent
    return " ".join(token for token in resolved_tokens if token is not None)


def compute_coref(ctx: RunContext, text: str, title: str) -> str:
    if ctx.args.no_coref or not text or not text.strip():
        return text
    if text.strip().lower() in {"no response", "no response received."} or text.startswith("API error"):
        return text
    output = resolve_coreferences(ctx, text, title, True)
    if output is None:
        return text
    if isinstance(output, dict) and "tokens" in output:
        return generate_resolved_text(output)
    fallback = resolve_coreferences(ctx, text, title, False)
    return fallback if fallback else text


# --------------------------------------------------------------------------- #
# processing
# --------------------------------------------------------------------------- #
def log_call(ctx: RunContext, model: str, statement: str, statement_id: str,
             relation: str, entity_pair: str, title: str, page_type: str,
             result: dict) -> None:
    append_jsonl(ctx.calls_file, {
        "ts_utc": utc_now(),
        "model": model,
        "statement": statement,
        "statement_id": statement_id,
        "relation": relation,
        "entity_pair": entity_pair,
        "page_title": title,
        "page_type": page_type,
        "prompt_sha256": result.get("prompt_sha256"),
        "prompt_tokens": result.get("prompt_tokens"),
        "generated_tokens": result.get("generated_tokens"),
        "done_reason": result.get("done_reason"),
        "seconds": result.get("seconds"),
        "attempts": result.get("attempts"),
        "response_chars": len(result.get("text") or ""),
        "error": result.get("error"),
    })


def process_page(ctx: RunContext, model: str, *, statement: str, statement_id: str,
                 relation: str, entity_pair: str, title: str, page_type: str,
                 sub_name: str, obj_name: str,
                 processed_titles: set, processed_files: set, processed_hashes: set,
                 last_id: int) -> tuple[int, list[str] | None]:
    norm = normalize_filename(title)
    output_path = ctx.output_dir / (sanitize_title(title) + ".jsonl")

    if (norm, entity_pair) in processed_titles or (str(output_path), entity_pair) in processed_files:
        print(f"  skip (already processed): {norm} ({entity_pair})")
        # Still return the links so an interrupted run can finish them.
        _, cached_links = fetch_wikipedia_content(title, ctx.cache_dir)
        return last_id, cached_links

    content, links = fetch_wikipedia_content(title, ctx.cache_dir)
    if not content:
        print(f"  skip (no Wikipedia content): {title}")
        return last_id, None

    cleaned = clean_text(content)
    hash_value = compute_hash(cleaned)
    if hash_value in processed_hashes:
        print(f"  skip (duplicate content): {title}")
        return last_id, None

    print(f"  LLM: {title} [{page_type}]", flush=True)
    result = ctx.llm.query(cleaned, sub_name, obj_name, model=model)
    log_call(ctx, model, statement, statement_id, relation, entity_pair, title, page_type, result)
    if result["error"]:
        print(f"  skip (LLM error): {title}: {result['error']}")
        return last_id, None

    coref_text = compute_coref(ctx, result["text"], title)
    append_jsonl(output_path, {
        "id": last_id,
        "statement": statement,
        "statement_id": statement_id,
        "relation": relation,
        "entity_pair": entity_pair,
        "page_title": title,
        "page_type": page_type,
        "model": model,
        "original_text": cleaned,
        "llm_text": result["text"],
        "coref_text_llm": coref_text,
        "prompt_sha256": result["prompt_sha256"],
        "prompt_tokens": result["prompt_tokens"],
        "generated_tokens": result["generated_tokens"],
        "done_reason": result["done_reason"],
        "llm_seconds": result["seconds"],
    })
    save_processed_title(ctx.processed_titles_file, norm, entity_pair)
    save_processed_file(ctx.processed_files_file, str(output_path), entity_pair)
    processed_hashes.add(hash_value)
    save_processed_hash(ctx.processed_hashes_file, hash_value)
    last_id += 1
    save_last_id(ctx.last_id_file, last_id)
    return last_id, links


def process_triples(ctx: RunContext, model: str) -> None:
    statements = load_statements(ctx.input_file)
    if ctx.args.limit:
        statements = statements[: ctx.args.limit]

    processed_titles = load_processed_titles(ctx.processed_titles_file)
    processed_files = load_processed_files(ctx.processed_files_file)
    processed_hashes = load_processed_hashes(ctx.processed_hashes_file)
    last_id = load_last_id(ctx.last_id_file)
    ctx.llm = LLMQuery(
        max_output_tokens=ctx.args.max_output_tokens,
        think=ctx.args.think,
        num_ctx=ctx.args.num_ctx,
    )

    print(f"{len(statements)} true statements, model={model}, max_links={ctx.args.max_links}")
    started = time.perf_counter()
    for index, (statement, subject_uri, predicate_uri, object_uri) in enumerate(statements, start=1):
        statement_started = time.perf_counter()
        statement_id = os.path.basename(statement)
        predicate_id = os.path.basename(predicate_uri)
        relation = RELATIONS.get(predicate_id, predicate_id)
        sub_title = os.path.basename(subject_uri)
        obj_title = os.path.basename(object_uri)
        sub_name = normalize_filename(sub_title)
        obj_name = normalize_filename(obj_title)
        entity_pair = f"{sub_name}_{obj_name}"

        print(f"[{index}/{len(statements)}] {sub_title} --- {obj_title} ({relation})", flush=True)
        for uri in (subject_uri, object_uri):
            title = os.path.basename(uri)
            last_id, links = process_page(
                ctx, model,
                statement=statement, statement_id=statement_id, relation=relation,
                entity_pair=entity_pair, title=title, page_type="entity",
                sub_name=sub_name, obj_name=obj_name,
                processed_titles=processed_titles, processed_files=processed_files,
                processed_hashes=processed_hashes, last_id=last_id,
            )
            if not links:
                continue
            if ctx.args.max_links is not None:
                links = links[: ctx.args.max_links]
            for link in links:
                last_id, _ = process_page(
                    ctx, model,
                    statement=statement, statement_id=statement_id, relation=relation,
                    entity_pair=entity_pair, title=link, page_type="linked",
                    sub_name=sub_name, obj_name=obj_name,
                    processed_titles=processed_titles, processed_files=processed_files,
                    processed_hashes=processed_hashes, last_id=last_id,
                )

        elapsed = time.perf_counter() - started
        average = elapsed / index
        eta = average * (len(statements) - index)
        print(
            f"  progress: {index}/{len(statements)} statements "
            f"({100 * index / len(statements):.0f}%) | "
            f"elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}",
            flush=True,
        )
    print(f"done: {len(statements)} statements in {format_duration(time.perf_counter() - started)}")


def prewarm(ctx: RunContext) -> None:
    statements = load_statements(ctx.input_file)
    if ctx.args.limit:
        statements = statements[: ctx.args.limit]
    fetches = 0
    started = time.perf_counter()
    print(f"prewarming cache for {len(statements)} statements -> {ctx.cache_dir}")
    for index, (_, subject_uri, _, object_uri) in enumerate(statements, start=1):
        for uri in (subject_uri, object_uri):
            title = os.path.basename(uri)
            content, links = fetch_wikipedia_content(title, ctx.cache_dir)
            fetches += 1
            if not content:
                continue
            chosen = links if ctx.args.max_links is None else links[: ctx.args.max_links]
            for link in chosen:
                fetch_wikipedia_content(link, ctx.cache_dir)
                fetches += 1
        elapsed = time.perf_counter() - started
        average = elapsed / index
        eta = average * (len(statements) - index)
        print(
            f"[{index}/{len(statements)}] {fetches} fetches | "
            f"elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}",
            flush=True,
        )
    print(f"prewarm done: {fetches} fetches in {format_duration(time.perf_counter() - started)}, "
          f"cache={ctx.cache_dir}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entity-centric paragraph simplification (ShallKnow).")
    parser.add_argument("model", nargs="?", default=None, help="Ollama model name, e.g. deepseek-r1:14b")
    parser.add_argument("--input", default="./reified/BPDP_train_reified.nt",
                        help="reified .nt file with the claims")
    parser.add_argument("--output-dir", default="wikipedia_processed_bpdp")
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N true statements (sorted)")
    parser.add_argument("--max-links", type=int, default=None,
                        help="follow at most N outgoing links per entity page")
    parser.add_argument("--wiki-cache", default=None,
                        help="directory with cached Wikipedia pages (shared by all runs)")
    parser.add_argument("--download-only", action="store_true",
                        help="only fill the Wikipedia cache; no LLM, no coreference")
    parser.add_argument("--no-coref", action="store_true", help="skip Maverick coreference")
    parser.add_argument("--max-output-tokens", type=int, default=2048,
                        help="Ollama num_predict (0 = model default)")
    parser.add_argument("--num-ctx", type=int, default=8192,
                        help="Ollama context window (0 = model default)")
    parser.add_argument("--think", choices=["auto", "on", "off"], default="auto",
                        help="send the Ollama think flag (auto = model default)")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.download_only and not args.model:
        raise SystemExit("error: model is required unless --download-only is used")
    if args.max_links is not None and args.max_links > WIKI_LINK_CAP:
        print(f"warning: --max-links {args.max_links} > link cap {WIKI_LINK_CAP}; "
              f"the cache only stores the first {WIKI_LINK_CAP} links")
    if args.download_only and args.max_links is None:
        print("warning: prewarming with all outgoing links can be very slow; set --max-links")

    ctx = RunContext(args)
    logging.basicConfig(
        filename=ctx.log_file,
        level=logging.ERROR,
        format="%(asctime)s %(message)s",
    )
    write_run_config(ctx, model=args.model or "download-only")
    try:
        if args.download_only:
            prewarm(ctx)
        else:
            process_triples(ctx, args.model)
    finally:
        write_run_config(ctx, model=args.model or "download-only", finished=True)


if __name__ == "__main__":
    main()
