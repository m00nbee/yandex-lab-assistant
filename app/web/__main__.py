"""python -m app.web: local chat with real CV/OCR Vision + RAG (and demo fallback/Docs fixture).

Pass `--vision demo` to use fixture_vision instead of the real CV pipeline.
"""

import argparse
from pathlib import Path

import uvicorn

from ..agents.vision import vision_agent
from ..cv.config import load_config
from ..cv.ocr import ocr_image
from ..demo import fixture_docs, fixture_vision
from ..orchestrator import Orchestrator
from ..rag.evidence import with_rag_evidence
from ..rag.index import ROOT
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.web", description="Веб-чат AI-Лаборанта")
    parser.add_argument("--root", type=Path, default=ROOT, help="Корень data/ и logs/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--vision", choices=["real", "demo"], default="real")
    args = parser.parse_args()

    cfg = load_config()
    if args.vision == "demo":
        vision = fixture_vision
        ocr = None
        notice = "Демо-режим: Vision и Docs — тестовые заглушки, RAG — настоящий."
    else:
        vision = vision_agent
        ocr = ocr_image
        vlm_state = f"VLM ({cfg.vlm_model})" if cfg.has_vlm else "локальный CV (без ключа VLM)"
        notice = f"CV: YOLO+OpenCV+{vlm_state}, OCR и RAG — настоящие; Docs — тестовая заглушка."

    orchestrator = Orchestrator(
        args.root, vision, with_rag_evidence(fixture_docs),
        vision_timeout=25 if args.vision == "real" else None,
    )
    app = create_app(
        orchestrator,
        docs_dir=args.root / "data/docs",
        ocr=ocr,
        notice=notice,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
