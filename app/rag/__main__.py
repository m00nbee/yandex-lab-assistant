import argparse
import json
import sys
from pathlib import Path

from .index import DEFAULT_DOCS_DIR, DEFAULT_INDEX_DIR, build_index, load_index, requirement_warnings


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.rag", description="Локальный RAG")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR, help="Папка индекса")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Проиндексировать PDF")
    build.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR, help="Папка с PDF")
    build.add_argument(
        "--embeddings", metavar="MODEL",
        help="Модель sentence-transformers, например intfloat/multilingual-e5-small",
    )
    search = commands.add_parser("search", help="Поиск по индексу")
    search.add_argument("query")
    search.add_argument("-k", "--top-k", type=int, default=4)
    commands.add_parser("stats", help="Статистика индекса и проверка требований курса")
    args = parser.parse_args()

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "search":
        for hit in load_index(args.index).search(args.query, args.top_k):
            print(f"[{hit['file']}, стр. {hit['page_number']}] {hit['section']}  ({hit['score']})")
            print("   " + hit["text"][:300].replace("\n", " "))
        return

    if args.command == "build":
        meta = build_index(args.docs, args.index, embedding_model=args.embeddings)
        print(
            f"Готово: {meta['total_documents']} документов, {meta['total_pages']} страниц, "
            f"{meta['total_chunks']} фрагментов, помечено Safety Guard: {meta['flagged_chunks']}"
        )
    else:
        meta = load_index(args.index).meta
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    for warning in requirement_warnings(meta):
        print(f"Предупреждение: {warning}")


if __name__ == "__main__":
    main()
