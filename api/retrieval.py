"""
The retrieval pipeline, independent of the web layer.

Phase 1 collapsed /search and the chat proxy onto one function so they could
not drift apart. The evaluation harness needs to measure that same function
rather than a reimplementation of it, so it lives here instead of in the
FastAPI module, and api.main binds it to the server's application state.

Every stage reports what it decided through api.retrieval_trace, which is a
null object unless the server was started with --verbose.
"""

import time
from typing import List, Optional, Tuple

from api.config import get_config_value
from api.hybrid_search import (
    DEFAULT_ADAPTIVE_KEYWORD_WEIGHTING,
    DEFAULT_KEYWORD_BOOST_WEIGHT,
    DEFAULT_KEYWORD_STRONG_COVERAGE,
    DEFAULT_KEYWORD_STRONG_MARGIN,
)
from api.retrieval_trace import get_trace


def retrieval_settings() -> dict:
    """
    Every setting the retrieval pipeline reads, resolved once.

    Reads with an explicit None check: `or` would turn a deliberate 0 or False
    back into the fallback, which is how a configured relevance_threshold of
    0.0 became 0.05 and emptied every result set.
    """

    def value(key, fallback):
        configured = get_config_value(key)
        return fallback if configured is None else configured

    return {
        "relevance_threshold": value("relevance_threshold", 0.0),
        "reranker_enabled": value("reranker_enabled", False),
        "reranker_model": value("reranker_model", "lightweight"),
        # Candidates the reranker chooses from; 0 means top_k (rerank the final
        # answer only, the pre-existing behaviour).
        "reranker_pool": value("reranker_pool", 0),
        "keyword_search_mode": value("keyword_search_mode", "auto"),
        "semantic_search_mode": value("semantic_search_mode", "auto"),
        "query_expansion_enabled": value("query_expansion_enabled", False),
        "query_expansion_type": value("query_expansion_type", "none"),
        "max_search_candidates": get_config_value("max_search_candidates"),
        "web_search_enabled": value("web_search_enabled", False),
        "web_search_results": value("web_search_results", 3),
        "abstention_enabled": value("abstention_enabled", True),
        "lexical_evidence_floor": value("lexical_evidence_floor", 1.0),
        "semantic_confidence_floor": value("semantic_confidence_floor", 0.45),
        "adaptive_keyword_weighting": value(
            "adaptive_keyword_weighting", DEFAULT_ADAPTIVE_KEYWORD_WEIGHTING
        ),
        "keyword_boost_weight": value("keyword_boost_weight", DEFAULT_KEYWORD_BOOST_WEIGHT),
        "keyword_strong_coverage": value(
            "keyword_strong_coverage", DEFAULT_KEYWORD_STRONG_COVERAGE
        ),
        "keyword_strong_margin": value("keyword_strong_margin", DEFAULT_KEYWORD_STRONG_MARGIN),
    }


def _vector_dim(vector) -> Optional[int]:
    """Length of an embedding, whatever array type the embedder returns."""
    shape = getattr(vector, "shape", None)
    if shape is not None:
        return int(shape[0]) if len(shape) else None
    try:
        return len(vector)
    except TypeError:
        return None


def retrieve(
    query: str,
    top_k: int,
    *,
    db,
    bm25,
    embedder,
    cache=None,
    settings: Optional[dict] = None,
    allow_web: bool = True,
    detailed: bool = False,
    verbose: Optional[bool] = None,
):
    """
    Run the retrieval pipeline for one query.

    Args:
        query:     The user's question.
        top_k:     Number of chunks to return.
        db:        VectorDB instance, or None.
        bm25:      BM25Index instance, or None.
        embedder:  Embedder used for the query vector.
        cache:     Optional QueryCache. Pass None to bypass caching, which the
                   evaluation harness does so it measures retrieval rather than
                   cache hits.
        settings:  Pre-resolved settings, to avoid re-reading config per query.
        allow_web: Set False to keep an offline evaluation offline.

        detailed:  Return the full RetrievalOutcome instead of chunk text, so
                   the caller can see scores and why the pipeline abstained.
        verbose:   Print one line per stage to stdout. None defers to the
                   LOOKIN_VERBOSE environment variable (truthy values:
                   "1", "true", "yes", "on" — as ``lookin start
                   --verbose`` sets); True and False force it per call so
                   tests need not touch the environment.

    Returns:
        (chunks, search_mode), or (RetrievalOutcome, search_mode) when detailed.
    """
    from api.hybrid_search import search as hybrid_search
    from api.query_analyzer import QueryAnalyzer

    started = time.perf_counter()
    trace = get_trace(verbose)
    # With verbose off each ``trace.step(...)`` call below still builds its
    # kwargs dict (~microseconds against a ms-scale pipeline); no formatting
    # or I/O is reached because NullTrace.step is a no-op. Accepted cost of
    # keeping all call sites branch-free.

    if settings is None:
        settings = retrieval_settings()

    trace.step(
        "settings",
        keyword_mode=settings["keyword_search_mode"],
        semantic_mode=settings["semantic_search_mode"],
        reranker=settings["reranker_enabled"],
        reranker_model=settings["reranker_model"],
        threshold=settings["relevance_threshold"],
        abstention=settings["abstention_enabled"],
        evidence_floor=settings["lexical_evidence_floor"],
        cosine_floor=settings["semantic_confidence_floor"],
        max_candidates=settings["max_search_candidates"],
        web_search=settings["web_search_enabled"],
        expansion=settings["query_expansion_enabled"],
    )

    search_mode = QueryAnalyzer.select_search_mode(
        query, settings["keyword_search_mode"], settings["semantic_search_mode"]
    )
    trace.step("mode", search_mode=search_mode)

    # The cache holds the whole outcome, not just the chunk text, so the chat
    # proxy — which needs candidate indices for source attribution — can be
    # served from it too. Caching text alone silently excluded it.
    if cache is not None:
        cached = cache.get_search_result(query, search_mode, top_k)
        trace.step("cache", hit=cached is not None)
        if cached is not None:
            trace.step(
                "result",
                returned=len(cached.texts),
                abstained=cached.abstained,
                cache_hit=True,
                ms=(time.perf_counter() - started) * 1000.0,
            )
            return (cached if detailed else cached.texts), search_mode
    else:
        # No cache configured at all, which is not the same as a miss: the
        # evaluation harness passes None so it measures retrieval, not the cache.
        trace.step("cache", hit=None)

    query_embedding = cache.get_embedding(query) if cache is not None else None
    if query_embedding is None:
        # encode_query coalesces concurrent single-query calls into one model
        # pass; embedders without it (test doubles) fall back to a plain encode.
        encode_query = getattr(embedder, "encode_query", None)
        with trace.phase("embed") as fields:
            query_embedding = (
                encode_query(query) if encode_query else embedder.encode([query])[0]
            )
            fields["source"] = "embedder"
            fields["dim"] = _vector_dim(query_embedding)
            if cache is not None:
                cache.cache_embedding(query, query_embedding)
    else:
        trace.step("embed", source="cache", dim=_vector_dim(query_embedding))

    web_results = None
    if not allow_web:
        trace.step("web", skipped="disabled_by_caller")
    elif not settings["web_search_enabled"]:
        trace.step("web", skipped="not_configured")
    elif not QueryAnalyzer.is_time_sensitive(query):
        trace.step("web", skipped="not_time_sensitive")
    else:
        from api.web_search import web_search_manager

        web_results = web_search_manager.search(
            query, num_results=settings["web_search_results"]
        )
        trace.step("web", results=len(web_results or []))

    max_candidates = settings["max_search_candidates"]
    if max_candidates is None:
        max_candidates = top_k * 3

    # A reranker can only promote what it is shown: hand it a wider pool of
    # fused candidates when one is configured, and cut back to top_k after.
    rerank_pool = top_k
    if settings["reranker_enabled"]:
        rerank_pool = max(top_k, int(settings.get("reranker_pool") or 0))

    with trace.phase("hybrid") as fields:
        outcome = hybrid_search(
            query=query,
            query_embedding=query_embedding,
            vectordb=db,
            bm25_index=bm25,
            top_k=top_k,
            candidate_k=max(max_candidates, 10),
            relevance_threshold=settings["relevance_threshold"],
            search_mode=search_mode,
            web_results=web_results,
            query_expansion_enabled=settings["query_expansion_enabled"],
            query_expansion_type=settings["query_expansion_type"],
            abstention_enabled=settings["abstention_enabled"],
            lexical_evidence_floor=settings["lexical_evidence_floor"],
            semantic_confidence_floor=settings["semantic_confidence_floor"],
            adaptive_keyword_weighting=settings.get(
                "adaptive_keyword_weighting", DEFAULT_ADAPTIVE_KEYWORD_WEIGHTING
            ),
            keyword_boost_weight=settings.get(
                "keyword_boost_weight", DEFAULT_KEYWORD_BOOST_WEIGHT
            ),
            keyword_strong_coverage=settings.get(
                "keyword_strong_coverage", DEFAULT_KEYWORD_STRONG_COVERAGE
            ),
            keyword_strong_margin=settings.get(
                "keyword_strong_margin", DEFAULT_KEYWORD_STRONG_MARGIN
            ),
            pool_k=rerank_pool,
            trace=trace,
        )
        fields["candidates"] = len(outcome.candidates)
        fields["evidence"] = outcome.evidence
        fields["best_cosine"] = outcome.best_cosine

    if outcome.abstained:
        trace.step("abstain", reason=outcome.reason)

    with trace.phase("rerank") as fields:
        before = [c.text for c in outcome.candidates[:top_k]]
        fields["pool"] = len(outcome.candidates)
        if settings["reranker_enabled"] and outcome.candidates:
            from api.reranker import rerank_results

            ranked = rerank_results(
                query=query,
                documents=outcome.texts,
                top_k=top_k,
                reranker_enabled=True,
                reranker_model=settings["reranker_model"],
            )

            # Map the reordered text back to candidates one occurrence at a
            # time, so two chunks with identical text cannot collapse into one.
            remaining = list(outcome.candidates)
            reordered = []
            for text in ranked:
                for position, candidate in enumerate(remaining):
                    if candidate.text == text:
                        reordered.append(remaining.pop(position))
                        break
            outcome.candidates = reordered
        # An unavailable model returns the pool in fused order, uncut.
        outcome.candidates = outcome.candidates[:top_k]
        results = outcome.texts
        fields["enabled"] = bool(settings["reranker_enabled"])
        fields["model"] = settings["reranker_model"]
        fields["changed"] = results != before

    if cache is not None:
        cache.cache_search_result(query, search_mode, top_k, outcome)

    trace.step(
        "result",
        returned=len(results),
        abstained=outcome.abstained,
        cache_hit=False,
        ms=(time.perf_counter() - started) * 1000.0,
    )

    if detailed:
        return outcome, search_mode
    return results, search_mode
