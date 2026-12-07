#!/usr/bin/env python3
"""Optional offline dense vector sidecar builder for neveremem (--hybrid).

Generates `<memory-repo>/index.vectors.json` with L2-normalized entry-level and
line-level embeddings using a local ONNX model (fastembed, e.g. BAAI/bge-small-en-v1.5).

Usage:
    # Build sidecar index for a memory repository:
    python3 scripts/build_vectors.py <memory-repo> [--model BAAI/bge-small-en-v1.5] [--cache-dir ...]

    # Embed a single query from stdin (for `neveremem inject --hybrid --embed-cmd`):
    echo "What is Caroline's identity?" | python3 scripts/build_vectors.py --embed-query
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path


def _unquote_yaml_scalar(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        inner = s[1:-1]
        if s[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner.strip()
    return s


def _parse_entry(raw: str):
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    end = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end = idx
            break
    if end is None:
        return {}, raw
    fm = {}
    for ln in lines[1:end]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            fm[k.strip()] = _unquote_yaml_scalar(v)
    body = "\n".join(lines[end + 1 :]).strip()
    return fm, body


def _l2_norm(vec):
    n = math.sqrt(sum(x * x for x in vec))
    if n > 1e-12:
        return [round(float(x / n), 5) for x in vec]
    return [0.0 for _ in vec]


def _load_model(model_name: str, cache_dir: str | None):
    from fastembed import TextEmbedding

    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    return TextEmbedding(model_name=model_name, **kwargs)


def build_repo_vectors(repo: Path, model_name: str, cache_dir: str | None, quiet: bool = False):
    entries_dir = repo / "entries"
    if not entries_dir.is_dir():
        raise SystemExit(f"error: entries directory not found: {entries_dir}")

    entry_ids: list[str] = []
    entry_texts: list[str] = []
    entry_hashes: dict[str, str] = {}
    line_keys: list[str] = []
    line_texts: list[str] = []

    for md_path in sorted(entries_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        fm, body = _parse_entry(raw)
        status = fm.get("status", "active")
        if status and status != "active":
            continue
        eid = fm.get("id") or md_path.stem
        non_empty = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if not non_empty:
            continue
        # Fingerprint normalized non-empty lines so stale vectors are ignored after entry edits
        entry_hashes[eid] = hashlib.sha256("\n".join(non_empty).encode("utf-8")).hexdigest()[:16]
        # Contextualized entry text (header + keywords + truncated body)
        kws = fm.get("keywords", "")
        entry_summary = f"{eid} {kws} " + " ".join(non_empty)
        entry_ids.append(eid)
        entry_texts.append(entry_summary[:1500])

        # Contextualized line text (prefix session header if present for temporal/speaker grounding)
        hdr = non_empty[0] if (len(non_empty) > 1 and (non_empty[0].startswith("[") or non_empty[0].startswith("#"))) else ""
        for li, ln in enumerate(non_empty):
            # Strip noisy image descriptions for cleaner semantic embedding
            clean = re.sub(r"\[Image:[^\]]*\]", "", ln).strip()
            if not clean:
                clean = ln
            ctx_line = f"{hdr} {clean}".strip() if (hdr and li > 0) else clean
            line_keys.append(f"{eid}#{li}")
            line_texts.append(ctx_line[:512])

    model = _load_model(model_name, cache_dir)
    all_texts = entry_texts + line_texts
    vecs = list(model.embed(all_texts, batch_size=128))
    dim = len(vecs[0]) if vecs else 0

    entry_map = {eid: _l2_norm(vecs[i]) for i, eid in enumerate(entry_ids)}
    off = len(entry_ids)
    line_map = {lk: _l2_norm(vecs[off + i]) for i, lk in enumerate(line_keys)}

    out = {
        "model": model_name,
        "dim": dim,
        "hashes": entry_hashes,
        "entries": entry_map,
        "lines": line_map,
    }
    out_path = repo / "index.vectors.json"
    out_path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    if not quiet:
        print(f"indexed vectors: entries={len(entry_map)} lines={len(line_map)} dim={dim} -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Build optional dense vector sidecar for neveremem --hybrid")
    ap.add_argument("repo", nargs="?", help="Path to neveremem repository")
    ap.add_argument("--model", default=os.environ.get("NEVEREMEM_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    ap.add_argument("--cache-dir", default=os.environ.get("FASTEMBED_CACHE_PATH"))
    ap.add_argument("--embed-query", action="store_true", help="Embed query from stdin and print JSON float array")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.embed_query:
        q = sys.stdin.read().strip()
        if not q:
            raise SystemExit(1)
        model = _load_model(args.model, args.cache_dir)
        # BGE query prefix improves asymmetric retrieval recall
        q_in = f"Represent this sentence for searching relevant passages: {q}" if "bge-" in args.model.lower() else q
        vec = _l2_norm(next(iter(model.embed([q_in]))))
        print(json.dumps(vec, separators=(",", ":")))
        return

    if not args.repo:
        ap.error("missing <memory-repo>")
    build_repo_vectors(Path(args.repo), args.model, args.cache_dir, quiet=args.quiet)


if __name__ == "__main__":
    main()
