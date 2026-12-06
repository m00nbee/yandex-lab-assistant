"""python -m app.web: local chat with demo Vision/Docs agents plus the real RAG.

Replace fixture_vision and fixture_docs with the real adapters once CV and MCP are ready.
"""

import argparse
from pathlib import Path

import uvicorn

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
    args = parser.parse_args()

    orchestrator = Orchestrator(args.root, fixture_vision, with_rag_evidence(fixture_docs))
    app = create_app(
        orchestrator,
        docs_dir=args.root / "data/docs",
        notice="Vision и Docs пока недоступны: фото не анализируется, ответы лаборанта тестовые.",
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
