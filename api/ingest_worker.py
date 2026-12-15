"""
The clean-and-chunk half of ingestion, runnable in worker processes.

HTML cleaning and token-aware chunking are pure CPU work per article, and on
one core they cost as much as embedding the result. Workers each open their own
``Archive`` (libzim handles are not shareable across processes) and take a
contiguous range of entry ids. Results come back in range order, so the chunks
reach the single embedder/writer in exactly the order a serial walk produces —
chunk ids, and therefore the vector and keyword indexes, line up as before.

This module must stay free of torch: on macOS workers are spawned, and each one
imports this module afresh. The tokenizer arrives as a ``RustTokenizer``.
"""

from typing import List, Optional, Tuple

from api.chunker import chunk_text
from api.utils import clean_text, iterate_articles

# Per-process state, set by ``init_worker``.
_tokenizer = None
_max_tokens = None
_archives = {}


def article_chunks(article: dict, zim_path: str, tokenizer, max_tokens) -> Tuple[List[str], List[dict]]:
    """Clean one article and split it into chunks, each with its metadata."""
    clean = clean_text(article["text"])
    # Size chunks to what the embedding model can actually read, so no chunk
    # is indexed by its opening fragment alone.
    chunks = chunk_text(clean, overlap=30, tokenizer=tokenizer, max_tokens=max_tokens)
    if not chunks:
        return [], []
    meta = {
        "zim_title": article.get("zim_title"),
        "zim_path": article.get("zim_path") or zim_path,
        "article_title": article.get("title"),
        "entry_path": article.get("entry_path"),
    }
    return chunks, [dict(meta) for _ in chunks]


def init_worker(tokenizer, max_tokens) -> None:
    global _tokenizer, _max_tokens
    _tokenizer = tokenizer
    _max_tokens = max_tokens


def _archive(zim_path: str):
    from libzim.reader import Archive

    archive = _archives.get(zim_path)
    if archive is None:
        archive = _archives[zim_path] = Archive(zim_path)
    return archive


def chunk_range(task: Tuple[str, int, int]) -> Tuple[int, List[str], List[dict]]:
    """
    Clean and chunk the articles with entry ids in [start, stop).

    Returns (articles_with_chunks, chunks, metadata).
    """
    zim_path, start, stop = task
    articles = 0
    chunks: List[str] = []
    metadata: List[dict] = []
    for article in iterate_articles(zim_path, start, stop, archive=_archive(zim_path)):
        article_chunks_, article_meta = article_chunks(article, zim_path, _tokenizer, _max_tokens)
        if article_chunks_:
            articles += 1
            chunks.extend(article_chunks_)
            metadata.extend(article_meta)
    return articles, chunks, metadata


def entry_ranges(entry_count: int, parts: int) -> List[Tuple[int, int]]:
    """Split [0, entry_count) into ``parts`` contiguous, ordered ranges."""
    parts = max(1, min(parts, entry_count or 1))
    size, extra = divmod(entry_count, parts)
    ranges, start = [], 0
    for i in range(parts):
        stop = start + size + (1 if i < extra else 0)
        if stop > start:
            ranges.append((start, stop))
        start = stop
    return ranges


def default_workers(configured: Optional[int] = None) -> int:
    import os

    from api.env import getenv

    if configured is not None:
        return max(1, int(configured))
    env = getenv("LOOKIN_INGEST_WORKERS", "TENSOR_SERVE_INGEST_WORKERS")
    if env:
        return max(1, int(env))
    # Leave a core for the embedder, which runs in the parent meanwhile.
    return max(1, min(8, (os.cpu_count() or 2) - 1))
