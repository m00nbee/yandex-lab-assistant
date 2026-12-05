"""Local RAG over PDF datasheets with exact page references."""

from .index import (
    IndexNotBuilt,
    RagIndex,
    build_index,
    format_for_prompt,
    load_index,
    rag_search,
    requirement_warnings,
)

__all__ = [
    "IndexNotBuilt",
    "RagIndex",
    "build_index",
    "format_for_prompt",
    "load_index",
    "rag_search",
    "requirement_warnings",
]
