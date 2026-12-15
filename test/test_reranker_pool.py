"""
The reranker follow-ups to plan 11fd605a2ab3.

1. The reranker used to see only the final top_k chunks, so it could reorder
   them but never bring back a chunk fusion had ranked just below the cut.
   ``reranker_pool`` widens what it chooses from; 0 (the default) keeps the
   old behaviour, because measured on the python_docs evals a 15-wide pool
   costs passage and plain-English recall with either shipped model.
2. The model ids lacked the ``cross-encoder/`` organisation and only loaded
   through a sentence-transformers fallback.

A fake reranker stands in for the cross-encoder so no model loads.
"""

import numpy as np
import pytest

import api.config as cfg
import api.reranker as reranker
import api.search_profiles as search_profiles
from api.bm25_index import BM25Index
from api.hybrid_search import search
from api.retrieval import retrieval_settings, retrieve
from api.vectordb import VectorDB

CORPUS = [
    "asyncio event loop runs coroutines and callbacks",
    "asyncio streams provide reader and writer objects",
    "asyncio queues hand items between coroutines",
    "asyncio locks guard shared state between coroutines",
    "asyncio subprocess runs child processes from coroutines",
    "asyncio futures hold the result of a coroutine",
]
DIM = 8
QUERY = "asyncio coroutines"


class FakeEmbedder:
    def encode(self, texts):
        return [np.ones(DIM, dtype="float32") / np.sqrt(DIM) for _ in texts]


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CONFIG_FILE", str(tmp_path / "cfg.json"))
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".lookin_config.key")

    def build(corpus=CORPUS):
        db = VectorDB(dim=DIM)
        db.add(np.eye(DIM, dtype="float32")[: len(corpus)], list(corpus))
        bm25 = BM25Index()
        bm25.build(list(corpus))
        return db, bm25

    return build


@pytest.fixture
def fake_reranker(monkeypatch):
    """Reverses whatever it is shown and records how many chunks that was."""
    seen = {}

    def rerank_results(query, documents, top_k=None, reranker_enabled=True,
                       reranker_model="lightweight"):
        seen["shown"] = len(documents)
        ranked = list(reversed(documents))
        return ranked[:top_k] if top_k else ranked

    monkeypatch.setattr(reranker, "rerank_results", rerank_results)
    return seen


def _retrieve(db, bm25, top_k=2, **overrides):
    settings = {**retrieval_settings(), "abstention_enabled": False, **overrides}
    outcome, _mode = retrieve(
        QUERY, top_k, db=db, bm25=bm25, embedder=FakeEmbedder(), cache=None,
        settings=settings, allow_web=False, detailed=True, verbose=False,
    )
    return outcome


def _fused_order(db, bm25, n):
    """Pipeline order with the reranker off: what fusion alone returns."""
    return [c.index for c in _retrieve(db, bm25, top_k=n, reranker_enabled=False).candidates]


def test_pool_defaults_to_top_k(pipeline, fake_reranker):
    db, bm25 = pipeline()
    assert retrieval_settings()["reranker_pool"] == 0

    outcome = _retrieve(db, bm25, top_k=2, reranker_enabled=True)

    assert fake_reranker["shown"] == 2
    assert [c.index for c in outcome.candidates] == list(reversed(_fused_order(db, bm25, 2)))


def test_wider_pool_lets_the_reranker_promote_a_chunk_below_the_cut(pipeline, fake_reranker):
    db, bm25 = pipeline()
    fused = _fused_order(db, bm25, len(CORPUS))

    outcome = _retrieve(db, bm25, top_k=2, reranker_enabled=True, reranker_pool=len(CORPUS))

    assert fake_reranker["shown"] == len(CORPUS)
    got = [c.index for c in outcome.candidates]
    assert len(got) == 2
    # The reversed pool puts fusion's last two first: neither was in its top 2.
    assert got == list(reversed(fused))[:2]
    assert not set(got) & set(fused[:2])
    assert outcome.texts == [CORPUS[i] for i in got]


def test_pool_is_ignored_when_the_reranker_is_off(pipeline, fake_reranker):
    db, bm25 = pipeline()

    outcome = _retrieve(db, bm25, top_k=2, reranker_enabled=False, reranker_pool=len(CORPUS))

    assert "shown" not in fake_reranker
    assert [c.index for c in outcome.candidates] == _fused_order(db, bm25, 2)


def test_unavailable_model_still_returns_top_k_in_fused_order(pipeline, monkeypatch):
    db, bm25 = pipeline()
    # rerank_results returns its input unchanged and uncut when no model loads.
    monkeypatch.setattr(reranker, "rerank_results",
                        lambda query, documents, **kwargs: list(documents))

    outcome = _retrieve(db, bm25, top_k=2, reranker_enabled=True, reranker_pool=len(CORPUS))

    assert [c.index for c in outcome.candidates] == _fused_order(db, bm25, 2)


def test_identical_texts_stay_two_candidates(pipeline, fake_reranker):
    corpus = [CORPUS[0], CORPUS[0], *CORPUS[2:]]
    db, bm25 = pipeline(corpus)

    outcome = _retrieve(db, bm25, top_k=len(corpus), reranker_enabled=True)

    indices = [c.index for c in outcome.candidates]
    assert sorted(indices) == list(range(len(corpus)))


def test_search_pool_k_returns_the_wider_pool(pipeline):
    db, bm25 = pipeline()
    vector = FakeEmbedder().encode([QUERY])[0]
    common = dict(query=QUERY, query_embedding=vector, vectordb=db, bm25_index=bm25,
                  top_k=2, candidate_k=10, abstention_enabled=False)

    assert len(search(**common).candidates) == 2
    assert len(search(**common, pool_k=1).candidates) == 2  # never fewer than top_k
    wide = search(**common, pool_k=5).candidates
    assert len(wide) == 5
    assert [c.index for c in wide[:2]] == [c.index for c in search(**common).candidates]


def test_model_ids_are_full_hugging_face_ids():
    for table in (reranker.RERANKER_MODELS, search_profiles.RERANKER_MODELS):
        for name in table.values():
            assert name.startswith("cross-encoder/"), name
