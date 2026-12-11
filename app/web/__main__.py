"""python -m app.web: local chat with real CV/OCR Vision + RAG (and an explicit fixture-based demo).

Pass `--vision demo` to use fixture_vision instead of the real CV pipeline.
"""

import argparse
import os
from functools import partial
from pathlib import Path

import uvicorn

from ..agents.docs import docs_agent
from ..agents.vision import vision_agent
from ..demo import fixture_docs, fixture_vision
from ..orchestrator import Orchestrator
from ..rag.evidence import with_rag_evidence
from ..rag.index import ROOT, rag_search
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.web", description="Веб-чат AI-Лаборанта")
    parser.add_argument("--root", type=Path, default=ROOT, help="Корень data/ и logs/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--vision", choices=["real", "demo"], default="real")
    args = parser.parse_args()

    index_dir = Path(os.environ.get("RAG_INDEX_DIR", args.root / "data/rag_index"))
    search = partial(rag_search, index_dir=index_dir)
    if args.vision == "demo":
        docs = with_rag_evidence(fixture_docs, search)
        vision = fixture_vision
        ocr = None
        notice = "Демо-режим: Vision и Docs — тестовые заглушки, RAG — настоящий."
        orchestrator = Orchestrator(args.root, vision, docs)
    else:
        from ..cv.config import load_config
        from ..cv.ocr import ocr_image

        cfg = load_config()
        docs = partial(docs_agent, search=search)
        vision = vision_agent
        ocr = ocr_image
        vlm_state = f"VLM ({cfg.vlm_model})" if cfg.has_vlm else "локальный CV (без ключа VLM)"
        notice = f"CV: YOLO+OpenCV+{vlm_state}, OCR, RAG и FastMCP-симулятор (circuit-mcp)."
        orchestrator = Orchestrator(
            args.root, vision, docs,
            call_timeout=cfg.orch_call_timeout_seconds,
            turn_timeout=cfg.orch_turn_timeout_seconds,
            clarification_timeout=cfg.orch_clarification_timeout_seconds,
            vision_timeout=cfg.orch_vision_timeout_seconds,
        )
    app = create_app(
        orchestrator,
        docs_dir=args.root / "data/docs",
        index_dir=index_dir,
        ocr=ocr,
        notice=notice,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
