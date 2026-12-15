"""
Per-query keyword weighting in hybrid fusion.

A query keyword search answers decisively (its words together in one chunk,
well ahead of the next) fuses with the keyword list weighted up; every other
query must fuse exactly as plain RRF did.
"""

import numpy as np
import pytest

from api.bm25_index import BM25Index
from api.hybrid_search import keyword_strength, reciprocal_rank_fusion, search
from api.vectordb import VectorDB

DIM = 8

CORPUS = [
    "general notes about coroutines tasks and event loops in python programs",
    "the drain coroutine blocks until the transport write buffer falls below the low water mark",
    "raised garden beds improve drainage in heavy clay soil and warm earlier in spring",
    "reciprocal rank fusion sums one over sixty plus rank across every ranked list",
    "tasks wrap coroutines and the event loop schedules them on the python thread",
    "python programs use coroutines tasks event loops and futures for concurrency",
]


# ------------------------------------------------------------------ fusion math


def test_weights_none_is_plain_rrf():
    lists = [[1, 2, 3], [3, 2, 1]]
    assert reciprocal_rank_fusion(lists, k=60) == reciprocal_rank_fusion(lists, k=60, weights=None)


def test_unit_weights_equal_plain_rrf():
    lists = [[1, 2, 3], [3, 2, 1]]
    assert reciprocal_rank_fusion(lists, k=60, weights=[1.0, 1.0]) == reciprocal_rank_fusion(
        lists, k=60
    )


def test_weight_tips_a_tie_toward_the_weighted_list():
    lists = [[1, 2], [2, 1]]  # a perfect tie under plain RRF
    fused = reciprocal_rank_fusion(lists, k=60, weights=[1.0, 2.0])
    assert fused[0][0] == 2
    assert fused[0][1] == pytest.approx(1 / 62 + 2 / 61)


def test_weights_must_align_with_lists():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


# --------------------------------------------------------------- the signal


@pytest.fixture
def bm25():
    index = BM25Index(variant="bm25_okapi")
    index.build(list(CORPUS))
    return index


def test_a_quoted_phrase_is_decisive(bm25):
    query = "drain coroutine blocks until the transport write buffer falls below"
    coverage, margin = keyword_strength(query, bm25.search_scored(query, 5), bm25)
    assert coverage == pytest.approx(1.0)
    assert margin > 0.2


WEAK_QUERY = "which loop schedules futures for spring drainage"


def test_a_query_spread_over_chunks_is_not(bm25):
    # Its words sit in different chunks, so no single hit covers the query.
    coverage, _margin = keyword_strength(WEAK_QUERY, bm25.search_scored(WEAK_QUERY, 5), bm25)
    assert coverage < 0.9


def test_unscored_hits_measure_nothing(bm25):
    assert keyword_strength("drain", [(1, None)], bm25) == (0.0, 0.0)
    assert keyword_strength("drain", [], bm25) == (0.0, 0.0)


def test_a_lone_matching_chunk_has_full_margin(bm25):
    # BM25 pads with zero-score hits; the runner-up scoring 0 means full margin.
    query = "drain"
    hits = bm25.search_scored(query, 5)
    assert hits[0][1] > 0 and all(score == 0 for _, score in hits[1:])
    assert keyword_strength(query, hits, bm25)[1] == pytest.approx(1.0)


# ------------------------------------------------------------- both branches


class FixedOrderDB:
    """A semantic backend whose ranking the test sets, with cosine scores."""

    def __init__(self, order):
        self.order = order
        self.texts = list(CORPUS)

    def search_scored(self, _vector, k):
        return [(idx, 0.9 - 0.01 * rank) for rank, idx in enumerate(self.order[:k])]


def _search(query, db, bm25, adaptive, **kwargs):
    return search(
        query=query,
        query_embedding=np.zeros(DIM, dtype="float32"),
        vectordb=db,
        bm25_index=bm25,
        top_k=3,
        candidate_k=6,
        abstention_enabled=False,
        adaptive_keyword_weighting=adaptive,
        **kwargs,
    )


def test_strong_keyword_query_promotes_the_keyword_winner(bm25):
    query = "drain coroutine blocks until the transport write buffer falls below"
    # The embedding ranks the keyword winner (chunk 1) fourth.
    db = FixedOrderDB([0, 4, 5, 1, 2, 3])

    plain = _search(query, db, bm25, adaptive=False)
    adaptive = _search(query, db, bm25, adaptive=True)

    assert plain.candidates[0].index != 1, "test needs plain fusion to rank it below first"
    assert adaptive.candidates[0].index == 1


def test_weak_keyword_query_keeps_plain_fusion_order(bm25):
    db = FixedOrderDB([3, 1, 0, 2, 4, 5])

    plain = _search(WEAK_QUERY, db, bm25, adaptive=False)
    adaptive = _search(WEAK_QUERY, db, bm25, adaptive=True)

    assert [(c.index, c.rrf_score) for c in adaptive.candidates] == [
        (c.index, c.rrf_score) for c in plain.candidates
    ]


def test_thresholds_out_of_reach_keep_plain_fusion(bm25):
    query = "drain coroutine blocks until the transport write buffer falls below"
    db = FixedOrderDB([0, 4, 5, 1, 2, 3])

    plain = _search(query, db, bm25, adaptive=False)
    unreachable = _search(query, db, bm25, adaptive=True, keyword_strong_margin=1.01)

    assert [c.index for c in unreachable.candidates] == [c.index for c in plain.candidates]


def test_keyword_only_mode_is_unaffected(bm25):
    query = "drain coroutine blocks until the transport write buffer falls below"
    plain = _search(query, None, bm25, adaptive=False, search_mode="bm25")
    adaptive = _search(query, None, bm25, adaptive=True, search_mode="bm25")
    assert [(c.index, c.rrf_score) for c in adaptive.candidates] == [
        (c.index, c.rrf_score) for c in plain.candidates
    ]


def test_weight_10_lifts_a_keyword_winner_over_a_chunk_both_lists_like(bm25):
    """
    The failure mode behind rounds 1-3: keyword search ranks the gold chunk
    first, the embedding ranks it fourth, and a chunk keyword search ranks
    second is the embedding's first. At weight 2 that chunk still wins
    (2/62 + 1/61 > 2/61 + 1/64); at weight 10 the keyword winner does
    (10/61 + 1/64 > 10/62 + 1/61).
    """
    query = "drain coroutine blocks until the transport write buffer falls below"
    keyword_order = [idx for idx, _ in bm25.search_scored(query, len(CORPUS))]
    gold, runner_up = keyword_order[0], keyword_order[1]
    assert gold == 1
    rest = [idx for idx in keyword_order[2:]]
    db = FixedOrderDB([runner_up, rest[0], rest[1], gold] + rest[2:])

    weight_2 = _search(query, db, bm25, adaptive=True, keyword_boost_weight=2.0)
    weight_10 = _search(query, db, bm25, adaptive=True, keyword_boost_weight=10.0)

    assert weight_2.candidates[0].index == runner_up
    assert weight_10.candidates[0].index == gold


def test_shipped_defaults_turn_the_boost_on_at_weight_10(bm25, monkeypatch):
    import api.retrieval as retrieval

    monkeypatch.setattr(retrieval, "get_config_value", lambda key: None)
    settings = retrieval.retrieval_settings()
    assert settings["adaptive_keyword_weighting"] is True
    assert settings["keyword_boost_weight"] == 10.0

    # search() with no weighting arguments uses the same defaults.
    query = "drain coroutine blocks until the transport write buffer falls below"
    db = FixedOrderDB([0, 4, 5, 1, 2, 3])
    outcome = search(
        query=query,
        query_embedding=np.zeros(DIM, dtype="float32"),
        vectordb=db,
        bm25_index=bm25,
        top_k=3,
        candidate_k=6,
        abstention_enabled=False,
    )
    assert outcome.candidates[0].index == 1


def test_vectordb_wrapper_works_with_weighting(bm25):
    """The real VectorDB wrapper, so the backend lookup path is exercised too."""
    db = VectorDB(dim=DIM)
    db.add(np.eye(DIM, dtype="float32")[: len(CORPUS)], list(CORPUS))
    query = "drain coroutine blocks until the transport write buffer falls below"
    outcome = _search(query, db, bm25, adaptive=True)
    assert outcome.candidates[0].index == 1
