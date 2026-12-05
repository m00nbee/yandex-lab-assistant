"""Local hybrid index: BM25 always, dense embeddings when a model is configured.

Layout of the index directory:
  meta.json       documents, page counts, embedding model, build time
  chunks.jsonl    one chunk per line with file, page, section, text and safety flag
  embeddings.npy  optional, row i belongs to line i of chunks.jsonl
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from ..agents import safety
from ..storage import write_text
from .pdf import parse_pdf
from .text import expand_query, tokenize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = ROOT / "data/docs"
DEFAULT_INDEX_DIR = ROOT / "data/rag_index"
MIN_DOCUMENTS = 10
MIN_PAGES = 50
RRF_K = 60


class IndexNotBuilt(FileNotFoundError):
    pass


@dataclass
class IndexedChunk:
    id: str
    file: str
    page: int
    section: str
    text: str
    # Threat type from the Safety Guard; flagged chunks are never returned by default.
    flagged: str | None = None


class Embedder:
    """Optional dense encoder; requires sentence-transformers, which is not mandatory."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        # E5 models expect role prefixes; bge-m3 and most others do not.
        self._e5 = "e5" in model_name.casefold()

    def encode(self, texts: list[str], *, query: bool):
        if self._e5:
            prefix = "query: " if query else "passage: "
            texts = [prefix + text for text in texts]
        return self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=not query and len(texts) > 64,
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_index(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    *,
    embedding_model: str | None = None,
) -> dict:
    """Parse every PDF in docs_dir and replace the index in index_dir."""
    if embedding_model is None:
        embedding_model = os.environ.get("RAG_EMBEDDING_MODEL") or None
    pdfs = sorted(docs_dir.glob("*.pdf"), key=lambda path: path.name.casefold())
    if not pdfs:
        raise FileNotFoundError(f"В {docs_dir} нет PDF-файлов")
    chunks: list[IndexedChunk] = []
    documents = []
    for path in pdfs:
        parsed, pages, empty_pages = parse_pdf(path)
        for number, chunk in enumerate(parsed):
            verdict = safety.inspect("rag", chunk.text)
            chunks.append(IndexedChunk(
                id=f"{path.name}#p{chunk.page}-{number}",
                file=chunk.file, page=chunk.page, section=chunk.section,
                text=chunk.text, flagged=verdict.threat_type,
            ))
        documents.append({
            "file": path.name, "sha256": _sha256(path), "pages": pages,
            "chunks": len(parsed), "pages_without_text": empty_pages,
        })

    index_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = index_dir / "embeddings.npy"
    embeddings_path.unlink(missing_ok=True)
    if embedding_model:
        import numpy

        vectors = Embedder(embedding_model).encode(
            [chunk.text for chunk in chunks], query=False
        )
        numpy.save(embeddings_path, numpy.asarray(vectors, dtype="float32"))

    write_text(
        index_dir / "chunks.jsonl",
        "".join(json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks),
    )
    meta = {
        "version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": embedding_model,
        "documents": documents,
        "total_documents": len(documents),
        "total_pages": sum(item["pages"] for item in documents),
        "total_chunks": len(chunks),
        "flagged_chunks": sum(1 for chunk in chunks if chunk.flagged),
    }
    # meta.json is written last: its presence marks a complete index.
    write_text(index_dir / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return meta


def requirement_warnings(meta: dict) -> list[str]:
    warnings = []
    if meta["total_documents"] < MIN_DOCUMENTS:
        warnings.append(
            f"Документов {meta['total_documents']}, по требованиям курса нужно ≥ {MIN_DOCUMENTS}"
        )
    if meta["total_pages"] < MIN_PAGES:
        warnings.append(f"Страниц {meta['total_pages']}, по требованиям курса нужно ≥ {MIN_PAGES}")
    for item in meta["documents"]:
        if item["pages_without_text"]:
            warnings.append(
                f"{item['file']}: {item['pages_without_text']} стр. без текстового слоя "
                "(скан без OCR не попадёт в поиск)"
            )
    return warnings


class RagIndex:
    def __init__(self, directory: Path) -> None:
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            raise IndexNotBuilt(
                f"Индекс не найден в {directory}. Запустите: python -m app.rag build"
            )
        self.directory = directory
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with (directory / "chunks.jsonl").open(encoding="utf-8") as stream:
            self.chunks = [IndexedChunk(**json.loads(line)) for line in stream if line.strip()]

        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        self._terms: list[set[str]] = []
        for position, chunk in enumerate(self.chunks):
            tokens = tokenize(f"{chunk.section}\n{chunk.text}")
            self._lengths.append(len(tokens))
            counts = Counter(tokens)
            self._terms.append(set(counts))
            for term, count in counts.items():
                self._postings[term].append((position, count))
        self._average = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

        self._vectors = None
        self._embedder: Embedder | None = None
        model = self.meta.get("embedding_model")
        if model and (directory / "embeddings.npy").exists():
            import numpy

            self._vectors = numpy.load(directory / "embeddings.npy")
            self._model_name = model

    def _bm25(self, query: list[str], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self.chunks)
        for term in set(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, count in postings:
                norm = k1 * (1 - b + b * self._lengths[position] / self._average)
                scores[position] += idf * count * (k1 + 1) / (count + norm)
        return scores

    def _dense(self, query: str, limit: int) -> list[int]:
        if self._vectors is None:
            return []
        if self._embedder is None:
            self._embedder = Embedder(self._model_name)
        vector = self._embedder.encode([query], query=True)[0]
        similarity = self._vectors @ vector
        return [int(position) for position in similarity.argsort()[::-1][:limit]]

    def search(
        self, query: str, top_k: int = 4, *, require_terms: list[str] | None = None,
        include_flagged: bool = False,
    ) -> list[dict]:
        """Hybrid search. require_terms keeps only chunks that contain every given term."""
        tokens = expand_query(tokenize(query))
        required = {term for value in require_terms or [] for term in tokenize(value)}

        def allowed(position: int) -> bool:
            chunk = self.chunks[position]
            return (include_flagged or chunk.flagged is None) and required <= self._terms[position]

        lexical = self._bm25(tokens)
        lexical_rank = sorted(
            (position for position in lexical if allowed(position)),
            key=lambda position: lexical[position], reverse=True,
        )
        pool = max(top_k * 10, 50)
        dense_rank = [position for position in self._dense(query, pool) if allowed(position)]
        fused: dict[int, float] = defaultdict(float)
        for ranking in (lexical_rank[:pool], dense_rank):
            for rank, position in enumerate(ranking):
                fused[position] += 1 / (RRF_K + rank + 1)
        best = sorted(fused, key=lambda position: fused[position], reverse=True)[:top_k]
        return [
            {
                "text": self.chunks[position].text,
                "file": self.chunks[position].file,
                "section": self.chunks[position].section,
                "page_number": self.chunks[position].page,
                "score": round(fused[position], 6),
                "chunk_id": self.chunks[position].id,
            }
            for position in best
        ]


_cache: dict[Path, tuple[float, RagIndex]] = {}
_cache_lock = Lock()


def load_index(index_dir: Path | None = None) -> RagIndex:
    """Load once per process and reload automatically after a rebuild."""
    directory = (index_dir or Path(os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR))).resolve()
    meta = directory / "meta.json"
    if not meta.exists():
        raise IndexNotBuilt(f"Индекс не найден в {directory}. Запустите: python -m app.rag build")
    stamp = meta.stat().st_mtime
    with _cache_lock:
        cached = _cache.get(directory)
        if cached is None or cached[0] != stamp:
            cached = (stamp, RagIndex(directory))
            _cache[directory] = cached
        return cached[1]


def rag_search(query: str, top_k: int = 4, **options) -> list[dict]:
    """SDD §10 tool contract: text, file, section and the exact page_number."""
    return load_index(options.pop("index_dir", None)).search(query, top_k, **options)


def format_for_prompt(results: list[dict]) -> str:
    """Wrap chunks as data for an LLM; escaping prevents closing the tag from inside."""
    blocks = []
    for item in results:
        blocks.append(
            f'<rag_doc file="{html.escape(item["file"])}" page="{int(item["page_number"])}" '
            f'section="{html.escape(item["section"])}">\n'
            f"{html.escape(item['text'], quote=False)}\n</rag_doc>"
        )
    return "\n".join(blocks)
