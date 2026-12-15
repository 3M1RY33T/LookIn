"""
/load swaps the (vector, keyword) pair atomically, and parallel ingest produces
exactly the serial result.
"""

import pytest
from fastapi import HTTPException


def test_failed_bm25_load_keeps_the_old_pair(monkeypatch):
    from api import main

    old_db, old_bm25 = object(), object()
    monkeypatch.setattr(main.app_state, "db", old_db)
    monkeypatch.setattr(main.app_state, "bm25", old_bm25)
    monkeypatch.setattr(main.app_state, "db_loaded", True)
    monkeypatch.setattr(main.app_state, "db_name", "old_db")

    def broken_load_pair(name):
        raise ValueError("corrupt keyword index")

    monkeypatch.setattr(main, "load_pair", broken_load_pair)
    with pytest.raises(HTTPException):
        main.load_db("new_db")

    assert main.app_state.indexes() == (old_db, old_bm25)
    assert main.app_state.db_name == "old_db"


def test_load_swaps_both_indexes_together(monkeypatch):
    from api import main

    new_db, new_bm25 = object(), object()
    monkeypatch.setattr(main.app_state, "db", object())
    monkeypatch.setattr(main.app_state, "bm25", object())
    monkeypatch.setattr(main, "load_pair", lambda name: (new_db, new_bm25))

    result = main.load_db("new_db")

    assert main.app_state.indexes() == (new_db, new_bm25)
    assert result["search_mode"] == "hybrid"


def test_load_pair_raises_instead_of_returning_half_a_pair(tmp_path, monkeypatch):
    """A keyword index that exists but cannot be read must fail the whole load."""
    from api.vectordb import VectorDB, load_pair, save_collection

    monkeypatch.chdir(tmp_path)
    db = VectorDB(dim=4, variant="faiss_flat")
    db.add([[1.0, 0, 0, 0]], ["alpha"], [{}])
    save_collection("c", db)
    (tmp_path / "c.bm25").write_bytes(b"not an index")

    with pytest.raises(Exception):
        load_pair("c", dim=4)


def test_entry_ranges_cover_every_id_once_in_order():
    from api.ingest_worker import entry_ranges

    for count in (0, 1, 7, 100, 101):
        for parts in (1, 3, 8, 200):
            ranges = entry_ranges(count, parts)
            ids = [i for start, stop in ranges for i in range(start, stop)]
            assert ids == list(range(count))


def test_rust_tokenizer_chunks_like_the_model_tokenizer():
    from api.chunker import RustTokenizer, chunk_text
    from api.embedder import Embedder

    embedder = Embedder.for_ingest()
    rust = RustTokenizer.from_hf(embedder.tokenizer)
    text = " ".join(f"word{i} asyncio.gather(*aws) — café" for i in range(400))

    expected = chunk_text(text, overlap=30, tokenizer=embedder.tokenizer, max_tokens=embedder.max_tokens)
    assert chunk_text(text, overlap=30, tokenizer=rust, max_tokens=embedder.max_tokens) == expected
    assert len(expected) > 1
