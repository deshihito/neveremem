#!/usr/bin/env python3
"""Opt-in local Cross-Encoder reranker for `neveremem inject`.

Supports two zero-API local execution modes using fastembed ONNX models:
1. CLI stdin/stdout mode (for `--rerank-cmd "python3 scripts/rerank_candidates.py"`):
   Reads JSON `{"query": "...", "passages": ["...", ...]}` from stdin and prints
   a JSON array of float relevance scores to stdout.
2. Persistent HTTP server mode (for `--rerank-url http://127.0.0.1:8765/rerank`):
   `python3 scripts/rerank_candidates.py --serve 127.0.0.1:8765`
   Loads the Cross-Encoder model once in memory and serves `POST /rerank`.

Default model: `Xenova/ms-marco-MiniLM-L-6-v2` (~80 MB ONNX, fast CPU inference).
Multilingual alternative: `BAAI/bge-reranker-v2-m3-int8`.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def load_reranker(model_name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name)


def score_passages(reranker: Any, query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    return [float(s) for s in reranker.rerank(query, passages, batch_size=64)]


def serve_http(host: str, port: int, model_name: str) -> None:
    reranker = load_reranker(model_name)

    class RerankHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                query = str(req.get("query", ""))
                passages = [str(p) for p in req.get("passages", [])]
                scores = score_passages(reranker, query, passages)
                body = json.dumps(scores).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # pragma: no cover
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    httpd = ThreadingHTTPServer((host, port), RerankHandler)
    print(f"Reranker ready ({model_name}) on http://{host}:{port}/rerank", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Opt-in local Cross-Encoder reranker for neveremem")
    ap.add_argument(
        "--model",
        default="Xenova/ms-marco-MiniLM-L-6-v2",
        help="fastembed TextCrossEncoder model name",
    )
    ap.add_argument(
        "--serve",
        default="",
        help="Run persistent HTTP server on HOST:PORT (e.g. 127.0.0.1:8765)",
    )
    args = ap.parse_args()

    if args.serve:
        host, port_s = args.serve.rsplit(":", 1)
        serve_http(host, int(port_s), args.model)
        return 0

    req = json.loads(sys.stdin.read())
    reranker = load_reranker(args.model)
    scores = score_passages(
        reranker,
        str(req.get("query", "")),
        [str(p) for p in req.get("passages", [])],
    )
    print(json.dumps(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
