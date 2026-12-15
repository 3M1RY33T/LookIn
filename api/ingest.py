import multiprocessing
import time

from tqdm import tqdm

from api.bm25_index import BM25Index
from api.chunker import RustTokenizer
from api.embedder import Embedder
from api.durability import BuildLock
from api.ingest_worker import (
    article_chunks,
    chunk_range,
    default_workers,
    entry_ranges,
    init_worker,
)
from api.utils import iterate_articles
from api.vectordb import VectorDB, save_collection

# Chunks accumulated before each encode call. Larger batches let the encoder
# group similar lengths together, which costs less padding.
EMBED_BATCH_CHUNKS = 512

# Entry-id ranges handed out per worker. More, smaller ranges keep workers
# busy to the end and let embedding start before the last range is chunked.
RANGES_PER_WORKER = 8


def iter_chunks(zim_path: str, embedder, workers: int = None):
    """
    Yield ``(articles, chunks, metadata)`` for a ZIM, in serial order.

    With more than one worker, cleaning and chunking run in a process pool over
    contiguous entry-id ranges while the caller embeds; ``imap`` returns the
    ranges in order, so the concatenated chunks equal a serial walk exactly.
    """
    workers = default_workers(workers)
    if workers <= 1:
        for article in iterate_articles(zim_path):
            chunks, meta = article_chunks(
                article, zim_path, embedder.tokenizer, embedder.max_tokens
            )
            if chunks:
                yield 1, chunks, meta
        return

    from libzim.reader import Archive

    entry_count = Archive(zim_path).all_entry_count
    tasks = [
        (zim_path, start, stop)
        for start, stop in entry_ranges(entry_count, workers * RANGES_PER_WORKER)
    ]
    # Spawned workers must not import torch; the Rust tokenizer is the same
    # tokenizer the model uses, without the transformers wrapper.
    tokenizer = RustTokenizer.from_hf(embedder.tokenizer)
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        workers, initializer=init_worker, initargs=(tokenizer, embedder.max_tokens)
    ) as pool:
        yield from pool.imap(chunk_range, tasks)


def _run_ingestion(zim_path: str, output_name="zim_db", workers: int = None):
    # Bulk embedding: PyTorch batches long chunks 2.5x faster than ONNX.
    embedder = Embedder.for_ingest()
    db = None
    started = time.perf_counter()
    total_articles = 0

    batch_chunks = []
    batch_metadata = []

    def flush():
        nonlocal db, batch_chunks, batch_metadata
        embeddings = embedder.encode(batch_chunks)
        if db is None:
            db = VectorDB(dim=len(embeddings[0]))
        db.add(embeddings, batch_chunks, batch_metadata)
        batch_chunks, batch_metadata = [], []

    for articles, chunks, metadata in tqdm(iter_chunks(zim_path, embedder, workers)):
        total_articles += articles
        batch_chunks.extend(chunks)
        batch_metadata.extend(metadata)
        if len(batch_chunks) >= EMBED_BATCH_CHUNKS:
            flush()

    # Process remaining batch
    if batch_chunks:
        flush()

    if db is None:
        raise ValueError("No valid content found in ZIM file")

    # Build the keyword index before anything is written, so the collection
    # lands as one consistent set of files.
    bm25 = BM25Index()
    bm25.build(db.texts)
    save_collection(output_name, db, bm25)

    elapsed = time.perf_counter() - started
    print(
        f"[ingest] {output_name}: {total_articles} articles, {len(db.texts)} chunks "
        f"in {elapsed:.1f}s ({default_workers(workers)} worker(s))"
    )
    return {
        "status": "completed",
        "output": output_name,
        "total_articles": total_articles,
        "total_chunks": len(db.texts),
        "seconds": round(elapsed, 1),
    }


def run_ingestion(zim_path: str, output_name="zim_db", workers: int = None):
    """
    Build a collection, refusing to interleave with another build of the same
    one. Two concurrent ingests would leave a vector index and a keyword index
    that disagree about what a given chunk is.
    """
    with BuildLock(output_name, purpose="ingest"):
        return _run_ingestion(zim_path, output_name, workers)
