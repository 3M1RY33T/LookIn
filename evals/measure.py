"""
Measure ingest wall time and collection load RSS, for before/after comparisons.

    python evals/measure.py ingest <zim> <output_name>
    python evals/measure.py load <db_name>

Each prints one JSON line. ``load`` reports resident memory (from ``ps``) after
the libraries are imported and again after the vector and keyword indexes are
loaded and one search has run, so the delta is the collection's own footprint.
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _rss_mb() -> float:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True
    ).stdout
    return round(int(out.strip()) / 1024.0, 1)


def ingest(zim_path: str, output_name: str) -> dict:
    from api.ingest import run_ingestion
    from api.chunk_store import ChunkStore

    started = time.perf_counter()
    result = run_ingestion(zim_path, output_name)
    wall = time.perf_counter() - started
    return {
        "mode": "ingest",
        "wall_s": round(wall, 1),
        "chunks": len(ChunkStore.read(output_name)),
        "result": result,
    }


def load(name: str) -> dict:
    import numpy as np

    from api.bm25_index import BM25Index
    from api.vectordb import VectorDB

    before = _rss_mb()
    started = time.perf_counter()
    db = VectorDB(dim=384)
    db.load(name)
    bm25 = BM25Index()
    bm25.load(name)
    load_s = time.perf_counter() - started
    query = np.random.default_rng(0).standard_normal(384).astype("float32")
    idx = db.search_indices(query, 5)
    _ = [db.texts[i] for i in idx] + bm25.get_texts(bm25.search_indices("asyncio gather", 5))
    after = _rss_mb()
    return {
        "mode": "load",
        "variant": db.variant,
        "rss_before_mb": before,
        "rss_after_mb": after,
        "load_rss_mb": round(after - before, 1),
        "load_s": round(load_s, 3),
        "chunks": len(db.texts),
    }


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "ingest":
        print(json.dumps(ingest(sys.argv[2], sys.argv[3])))
    elif command == "load":
        print(json.dumps(load(sys.argv[2])))
    else:
        raise SystemExit(__doc__)
