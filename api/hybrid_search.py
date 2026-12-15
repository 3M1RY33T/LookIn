"""
Reciprocal Rank Fusion (RRF) and hybrid search combining FAISS + BM25 + Web Search.
Supports pluggable backends and query expansion strategies.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from api.query_expansion import get_expander
from api.retrieval_trace import NullTrace

# Defaults measured on a 10,399-chunk corpus of Python documentation, over the
# four question families the evaluation harness generates:
#
#   family      top cosine (min / p10 / med)   summed IDF evidence (min / med)
#   passage         0.201 / 0.412 / 0.620            6.71 / 35.65
#   title           0.318 / 0.371 / 0.577            2.27 /  7.11
#   signature       0.382 / 0.444 / 0.627            2.30 / 13.04
#   nonsense        0.308 / 0.313 / 0.331            0.00 /  0.00
#
# Evidence separates the bands cleanly — nonsense scores exactly zero because
# none of its words are in the corpus, while the weakest real question scores
# 2.27. Cosine does not: nonsense reaches 0.381 against a real question at
# 0.201, so an absolute cosine floor alone would reject real questions to
# reject gibberish. Hence evidence first, cosine only as a second chance.
DEFAULT_LEXICAL_EVIDENCE_FLOOR = 1.0
DEFAULT_SEMANTIC_CONFIDENCE_FLOOR = 0.45

# Per-query keyword weighting. A query whose words sit together in one chunk
# that keyword search ranks well clear of the rest (a quoted phrase, an exact
# identifier) is better served by keyword ranking than by an equal vote with
# the embedding; a plain-English question is not. One fixed weight cannot
# serve both, so the weight is decided per query, from the keyword scores.
# On by default at weight 10 (tuning round 4, approved past the 3-round cap).
# Rounds 1-3 (weight 2-3) left passage recall on a re-ingested store below
# baseline: a boosted keyword rank-1 chunk still lost to a chunk both lists
# ranked well. Weight 10 lifts re-ingested passage recall from 0.896 to 0.966
# (5-seed mean) with title, signature, nonsense abstention and plain-English
# recall/MRR/P@1 unchanged on both the tune and the holdout questions (see
# evals/after-adaptive-python-docs.json and README "Per-query keyword
# weighting").
DEFAULT_ADAPTIVE_KEYWORD_WEIGHTING = True
DEFAULT_KEYWORD_BOOST_WEIGHT = 10.0
DEFAULT_KEYWORD_STRONG_COVERAGE = 0.95
DEFAULT_KEYWORD_STRONG_MARGIN = 0.0


@dataclass
class Candidate:
    """One retrieved chunk, with the scores that produced it."""

    index: int
    text: str
    rrf_score: float = 0.0
    cosine: Optional[float] = None
    keyword_score: Optional[float] = None
    sources: tuple = ()

    @property
    def is_web(self) -> bool:
        return "web" in self.sources


@dataclass
class RetrievalOutcome:
    """Candidates plus why the pipeline answered or abstained."""

    candidates: List[Candidate] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    evidence: float = 0.0
    best_cosine: float = 0.0

    @property
    def texts(self) -> List[str]:
        return [c.text for c in self.candidates]


def reciprocal_rank_fusion(
    ranked_lists: List[List[int]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Tuple[int, float]]:
    """
    Merge multiple ranked lists of chunk indices using Reciprocal Rank Fusion.

    Formula:  score(d) = Σ  w_i / (k + rank_i(d))   for each list i containing d
    Rank is 1-based. k=60 is the standard default from the original RRF paper.

    Args:
        ranked_lists: Each inner list is a sequence of chunk indices, best first.
        k:            RRF constant — higher values dampen the impact of top ranks.
        weights:      Optional per-list weight, aligned with ranked_lists. None
                      means every list weighs 1.0 (plain RRF).

    Returns:
        List of (chunk_index, rrf_score) sorted by score descending.
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError(
            f"weights has {len(weights)} entries for {len(ranked_lists)} ranked lists"
        )
    scores: Dict[int, float] = {}
    for position, ranked in enumerate(ranked_lists):
        weight = 1.0 if weights is None else float(weights[position])
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def keyword_strength(
    query: str,
    keyword_hits: List[Tuple[int, Optional[float]]],
    bm25_index,
) -> Tuple[float, float]:
    """
    How decisively keyword search answered this query: (coverage, margin).

    coverage  share of the query's IDF found in the top keyword hit's text — 1.0
              when every corpus word of the query is in that one chunk.
    margin    (score#1 - score#2) / score#1 — how far the top hit leads.

    Returns (0.0, 0.0) when it cannot be measured (no scores, no evidence
    method, nothing retrieved), so an unmeasurable query falls back to plain
    fusion rather than being boosted on no evidence.
    """
    if not keyword_hits or keyword_hits[0][1] is None:
        return 0.0, 0.0
    if not hasattr(bm25_index, "term_evidence"):
        return 0.0, 0.0

    from api.lexical import tokenize

    evidence = bm25_index.term_evidence(query)
    total = float(sum(evidence.values()))
    top_index, top_score = keyword_hits[0]
    texts = getattr(bm25_index, "texts", None)
    if total <= 0.0 or texts is None or top_index >= len(texts) or not top_score:
        return 0.0, 0.0

    top_terms = set(tokenize(texts[top_index]))
    coverage = sum(idf for term, idf in evidence.items() if term in top_terms) / total

    second = keyword_hits[1][1] if len(keyword_hits) > 1 else 0.0
    margin = (top_score - (second or 0.0)) / top_score
    return coverage, margin


def max_rrf_score(num_ranked_lists: int, rrf_k: int = 60) -> float:
    """
    Highest score RRF can produce, for a chunk ranked first in every list.

    RRF scores are rank-derived and bounded, not relevance values: with the
    default rrf_k of 60 even a unanimous first place scores only
    ``num_lists / 61``. A threshold set above this silently empties every
    result set, so callers validating a configured threshold check it here.
    """
    return num_ranked_lists / (rrf_k + 1.0)


def _expand_query(
    query: str,
    expansion_type: str,
    vectordb,
    bm25_index,
) -> str:
    """
    Expand a query before keyword retrieval.

    Pseudo-relevance feedback needs a first retrieval pass to feed back from;
    without one it returns the query unchanged, which is what the 'production'
    profile was silently doing. Run that pass here and hand the expander its
    top-1 result.
    """
    expander = get_expander(expansion_type)

    if expansion_type != "prf":
        return expander.expand(query)

    top_result = None
    if bm25_index is not None:
        hits = bm25_index.search_indices(query, 1)
        if hits:
            texts = bm25_index.texts
            if hits[0] < len(texts):
                top_result = texts[hits[0]]

    return expander.expand(query, top_result=top_result)


def _scored(backend, probe, k, fallback_attr):
    """
    Ask a backend for (index, score) pairs, tolerating older backends.

    Test doubles and third-party backends may only implement search_indices;
    those degrade to rank-derived scores rather than failing.
    """
    if backend is None:
        return []
    if hasattr(backend, "search_scored"):
        return list(backend.search_scored(probe, k))
    getter = getattr(backend, fallback_attr, None)
    if getter is None:
        return []
    return [(idx, None) for idx in getter(probe, k)]


def _backend_of(vectordb):
    """The semantic backend, whether handed a VectorDB wrapper or a backend."""
    return getattr(vectordb, "backend", vectordb)


def search(
    query: str,
    query_embedding,
    vectordb,
    bm25_index,
    top_k: int = 5,
    candidate_k: Optional[int] = None,
    rrf_k: int = 60,
    relevance_threshold: float = 0.0,
    search_mode: str = "hybrid",
    web_results: Optional[List] = None,
    query_expansion_enabled: bool = False,
    query_expansion_type: str = "none",
    abstention_enabled: bool = True,
    lexical_evidence_floor: float = DEFAULT_LEXICAL_EVIDENCE_FLOOR,
    semantic_confidence_floor: float = DEFAULT_SEMANTIC_CONFIDENCE_FLOOR,
    *,
    adaptive_keyword_weighting: bool = DEFAULT_ADAPTIVE_KEYWORD_WEIGHTING,
    keyword_boost_weight: float = DEFAULT_KEYWORD_BOOST_WEIGHT,
    keyword_strong_coverage: float = DEFAULT_KEYWORD_STRONG_COVERAGE,
    keyword_strong_margin: float = DEFAULT_KEYWORD_STRONG_MARGIN,
    pool_k: Optional[int] = None,
    trace=None,
) -> RetrievalOutcome:
    """
    Hybrid retrieval returning scored candidates, and a reason when it abstains.

    Ordering is still Reciprocal Rank Fusion, but each candidate now carries the
    scores that produced it, so a threshold has something real to threshold on.

    Abstention uses a two-tier gate, in loci's shape: a question is answered if
    it is **lexically grounded** — its words exist in the corpus, weighted by
    IDF — **or** **semantically confident** — some chunk is close enough in
    embedding space. Requiring both would reject exactly the questions
    embeddings were added for; requiring neither is how the pipeline came to
    answer gibberish with confident documentation.

    ``trace`` is the pipeline's api.retrieval_trace handle, when it has one: the
    signals this function alone can see — how many hits each retriever returned,
    how many lists fused, and what the gate measured — land on the same console
    as the stages around it. It defaults to a null trace, so callers and tests
    that do not care are unchanged.

    ``adaptive_keyword_weighting`` gives the keyword list ``keyword_boost_weight``
    in fusion for a query keyword search answered decisively (see
    :func:`keyword_strength`); every other query fuses with equal weights,
    exactly as plain RRF. On by default (weight 10), as in the retrieval
    pipeline; pass ``adaptive_keyword_weighting=False`` for plain fusion.

    ``pool_k`` returns that many fused candidates instead of ``top_k`` (never
    fewer), so a second-stage reranker can choose among more than the final
    answer. Callers that set it cut back to ``top_k`` themselves.
    """
    if trace is None:
        trace = NullTrace()

    if search_mode is None:
        trace.step(
            "gate",
            reason="search_disabled",
            evidence=None,
            best_cosine=None,
            grounded=None,
            confident=None,
        )
        return RetrievalOutcome(abstained=True, reason="search_disabled")

    if candidate_k is None:
        candidate_k = top_k * 3

    expanded_query = query
    if query_expansion_enabled and query_expansion_type != "none":
        expanded_query = _expand_query(query, query_expansion_type, vectordb, bm25_index)

    ranked_lists: List[List[int]] = []
    list_weights: List[float] = []
    base_texts: List[str] = []
    cosine_by_index: Dict[int, float] = {}
    keyword_by_index: Dict[int, float] = {}
    keyword_hits: List[Tuple[int, Optional[float]]] = []
    keyword_position: Optional[int] = None

    # --- FAISS semantic search ---
    if search_mode in ("hybrid", "faiss", "hybrid_web") and vectordb is not None:
        with trace.phase("semantic") as fields:
            hits = _scored(
                _backend_of(vectordb), query_embedding, candidate_k, "search_indices"
            )
            fields["hits"] = len(hits)
        if hits:
            ranked_lists.append([idx for idx, _ in hits])
            list_weights.append(1.0)
            base_texts = vectordb.texts
            cosine_by_index = {idx: score for idx, score in hits if score is not None}

    # --- BM25 keyword search ---
    if search_mode in ("hybrid", "bm25") and bm25_index is not None:
        with trace.phase("keyword") as fields:
            hits = _scored(bm25_index, expanded_query, candidate_k, "search_indices")
            fields["hits"] = len(hits)
        if hits:
            keyword_position = len(ranked_lists)
            ranked_lists.append([idx for idx, _ in hits])
            list_weights.append(1.0)
            keyword_hits = hits
            if not base_texts:
                base_texts = bm25_index.texts
            keyword_by_index = {idx: score for idx, score in hits if score is not None}

    # --- Web results occupy index space after the indexed chunks ---
    web_texts: List[str] = []
    if web_results:
        web_texts = [result.to_chunk_text() for result in web_results]
        offset = len(base_texts)
        ranked_lists.append(list(range(offset, offset + len(web_texts))))
        list_weights.append(1.0)

    if not ranked_lists or (not base_texts and not web_texts):
        trace.step(
            "gate",
            reason="no_index",
            evidence=None,
            best_cosine=None,
            grounded=None,
            confident=None,
        )
        return RetrievalOutcome(abstained=True, reason="no_index")

    # --- Per-query keyword weight, decided from the keyword scores ---
    keyword_boosted = False
    weight_fields: dict = {}
    if adaptive_keyword_weighting and keyword_position is not None and len(ranked_lists) > 1:
        coverage, margin = keyword_strength(query, keyword_hits, bm25_index)
        keyword_boosted = (
            coverage >= keyword_strong_coverage and margin >= keyword_strong_margin
        )
        if keyword_boosted:
            list_weights[keyword_position] = float(keyword_boost_weight)
        weight_fields = {
            "keyword_coverage": round(coverage, 3),
            "keyword_margin": round(margin, 3),
            "keyword_weight": list_weights[keyword_position],
        }

    if len(ranked_lists) == 1:
        fused = [(idx, 1.0 / (rrf_k + rank)) for rank, idx in enumerate(ranked_lists[0], start=1)]
    elif keyword_boosted:
        fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k, weights=list_weights)
    else:
        fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k)

    trace.step("fuse", lists=len(ranked_lists), fused=len(fused), **weight_fields)

    # --- Two-tier gate, on the question as a whole ---
    #
    # Only judge with signals actually available. A backend that reports no
    # scores tells us nothing about relevance, and abstaining on the absence of
    # a measurement — rather than on a measurement of absence — would silence
    # every index that has not implemented scoring.
    has_lexical_signal = bm25_index is not None and hasattr(bm25_index, "term_evidence")
    has_semantic_signal = bool(cosine_by_index)

    # float() because sum({}) is an int: RetrievalOutcome.evidence is typed
    # float, and a zero that prints as "0" in the trace reads as a different
    # kind of number than the scores beside it.
    evidence = (
        float(sum(bm25_index.term_evidence(query).values()))
        if has_lexical_signal
        else 0.0
    )
    best_cosine = max(cosine_by_index.values(), default=0.0)

    can_judge = has_lexical_signal or has_semantic_signal
    grounded = has_lexical_signal and evidence >= lexical_evidence_floor
    confident = has_semantic_signal and best_cosine >= semantic_confidence_floor

    # Reported before the early return below, and both tiers whether or not the
    # gate is consulted: a rejection that does not say which tier rejected it,
    # and by how much, is the reason this trace exists.
    trace.step(
        "gate",
        evidence=evidence,
        best_cosine=best_cosine,
        grounded=grounded,
        confident=confident,
    )

    if abstention_enabled and can_judge and not web_texts:
        if not grounded and not confident:
            return RetrievalOutcome(
                abstained=True,
                reason="no_lexical_or_semantic_evidence",
                evidence=evidence,
                best_cosine=best_cosine,
            )

    total = len(base_texts) + len(web_texts)
    keep = max(top_k, pool_k or 0)
    seen: set = set()
    candidates: List[Candidate] = []
    for idx, score in fused:
        if idx in seen or idx >= total:
            continue
        if score < relevance_threshold:
            break
        seen.add(idx)
        is_web = idx >= len(base_texts)
        sources = []
        if idx in cosine_by_index:
            sources.append("faiss")
        if idx in keyword_by_index:
            sources.append("bm25")
        if is_web:
            sources.append("web")
        candidates.append(
            Candidate(
                index=idx,
                text=web_texts[idx - len(base_texts)] if is_web else base_texts[idx],
                rrf_score=score,
                cosine=cosine_by_index.get(idx),
                keyword_score=keyword_by_index.get(idx),
                sources=tuple(sources),
            )
        )
        if len(candidates) >= keep:
            break

    return RetrievalOutcome(
        candidates=candidates,
        abstained=not candidates,
        reason="" if candidates else "no_candidates",
        evidence=evidence,
        best_cosine=best_cosine,
    )


def hybrid_search(
    query: str,
    query_embedding,
    vectordb,
    bm25_index,
    top_k: int = 5,
    candidate_k: Optional[int] = None,
    rrf_k: int = 60,
    relevance_threshold: float = 0.0,
    search_mode: str = "hybrid",
    web_results: Optional[List] = None,
    query_expansion_enabled: bool = False,
    query_expansion_type: str = "none",
    *,
    trace=None,
) -> List[str]:
    """
    Text-only view of :func:`search`, kept for callers that want chunks alone.

    Abstention is off here: this signature cannot express *why* nothing came
    back, and a caller that cannot tell "no match" from "no index" should not
    be silently given an empty list.
    """
    return search(
        query=query,
        query_embedding=query_embedding,
        vectordb=vectordb,
        bm25_index=bm25_index,
        top_k=top_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        relevance_threshold=relevance_threshold,
        search_mode=search_mode,
        web_results=web_results,
        query_expansion_enabled=query_expansion_enabled,
        query_expansion_type=query_expansion_type,
        abstention_enabled=False,
        trace=trace,
    ).texts
