"""
`lookin start --verbose` turns the retrieval pipeline into a trace.

Two things matter, and both are pinned here. The default path must print
nothing at all — a stray line would pollute every server log and the desktop
app's log panel, which reads this server's stdout. And with the flag on, every
stage must report the numbers that decided the result, including the ones that
made it abstain, because an empty result set was previously indistinguishable
from a pipeline that never ran.
"""

import os
import re

import numpy as np
import pytest

import api.config as cfg
from api.bm25_index import BM25Index
from api.retrieval import retrieve, retrieval_settings
from api.retrieval_trace import NullTrace, RetrievalTrace, get_trace
from api.vectordb import VectorDB

CORPUS = [
    "asyncio.gather runs awaitables concurrently and returns their results in order",
    "the drain coroutine blocks until the transport write buffer falls below the low water mark",
    "raised garden beds improve drainage in heavy clay soil and warm earlier in spring",
    "reciprocal rank fusion sums one over sixty plus rank across every ranked list",
]

DIM = 8

# Every stage retrieve() and search() can emit, in pipeline order. The
# intra-search stages sit inside `hybrid` because that is where they run.
PIPELINE_ORDER = [
    "settings",
    "mode",
    "cache",
    "embed",
    "web",
    "semantic",
    "keyword",
    "fuse",
    "gate",
    "hybrid",
    "rerank",
    "result",
]


class FakeEmbedder:
    """Returns one fixed vector, so no model loads and the score is known."""

    def __init__(self, vector):
        self.vector = vector

    def encode(self, texts):
        return [self.vector for _ in texts]


def _one_hot(index=0):
    return np.eye(DIM, dtype="float32")[index]


def _low_similarity_vector():
    """
    A real direction, low similarity to every one-hot chunk.

    Cosine with each chunk is 1/sqrt(8) = 0.354, under the 0.45 floor, which is
    what it takes to reach the gate: a vector with no direction, or a query with
    no indexed terms alone, would still be caught by the other tier.
    """
    return np.ones(DIM, dtype="float32") / np.sqrt(DIM)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """An isolated config and a small index, as the abstention suite builds one."""
    monkeypatch.setattr(cfg, "CONFIG_FILE", str(tmp_path / "cfg.json"))
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".lookin_config.key")

    db = VectorDB(dim=DIM)
    db.add(np.eye(DIM, dtype="float32")[: len(CORPUS)], list(CORPUS))
    bm25 = BM25Index()
    bm25.build(list(CORPUS))
    return db, bm25, retrieval_settings()


def _run(pipeline, query, vector, **settings_overrides):
    db, bm25, settings = pipeline
    if settings_overrides:
        settings = {**settings, **settings_overrides}
    return retrieve(
        query,
        3,
        db=db,
        bm25=bm25,
        embedder=FakeEmbedder(vector),
        cache=None,
        settings=settings,
        allow_web=False,
        detailed=True,
    )


def _trace_lines(capsys):
    return [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[retrieval]")
    ]


def _step_names(lines):
    return [re.search(r"step=(\S+)", line).group(1) for line in lines]


# ------------------------------------------------------------------ the switch


def test_get_trace_reads_the_environment_at_call_time(monkeypatch):
    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_VERBOSE", raising=False)
    assert isinstance(get_trace(), NullTrace)

    monkeypatch.setenv("LOOKIN_VERBOSE", "1")
    assert isinstance(get_trace(), RetrievalTrace)

    # An explicit override wins either way, so tests and the evaluation
    # harness stay quiet regardless of the environment.
    assert isinstance(get_trace(False), NullTrace)
    assert isinstance(get_trace(True), RetrievalTrace)


def test_the_pre_rename_variable_still_turns_the_trace_on(monkeypatch):
    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.setenv("TENSOR_SERVE_VERBOSE", "1")

    with pytest.warns(FutureWarning, match="set LOOKIN_VERBOSE"):
        assert isinstance(get_trace(), RetrievalTrace)


def test_a_phase_that_raises_still_names_itself(capsys):
    # `phase` emits in `finally`, so the line a dying stage produces is the
    # one that names the stage and its elapsed time.
    trace = RetrievalTrace()
    with pytest.raises(RuntimeError):
        with trace.phase("embed") as fields:
            fields["dim"] = 512
            raise RuntimeError("boom")

    lines = _trace_lines(capsys)
    assert len(lines) == 1
    assert "step=embed" in lines[0]
    assert "dim=512" in lines[0]
    assert "ms=" in lines[0]


def test_parse_args_publishes_the_flag(monkeypatch):
    from cli import run_server

    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_VERBOSE", raising=False)

    assert run_server.parse_args(["--verbose"]).verbose is True
    assert os.environ["LOOKIN_VERBOSE"] == "1"


def test_parse_args_leaves_the_variable_alone_without_the_flag(monkeypatch):
    from cli import run_server

    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_VERBOSE", raising=False)

    assert run_server.parse_args([]).verbose is False
    assert "LOOKIN_VERBOSE" not in os.environ


# ------------------------------------------------------- silence by default


def test_nothing_is_printed_when_the_flag_is_off(pipeline, monkeypatch, capsys):
    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_VERBOSE", raising=False)

    _run(pipeline, "how does asyncio gather run awaitables concurrently", _one_hot())

    assert _trace_lines(capsys) == []


def test_the_trace_does_not_change_the_result(pipeline, monkeypatch, capsys):
    monkeypatch.delenv("LOOKIN_VERBOSE", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_VERBOSE", raising=False)
    query = "how does asyncio gather run awaitables concurrently"
    quiet, quiet_mode = _run(pipeline, query, _one_hot())
    capsys.readouterr()

    monkeypatch.setenv("LOOKIN_VERBOSE", "1")
    loud, loud_mode = _run(pipeline, query, _one_hot())

    assert loud_mode == quiet_mode
    assert [(c.index, c.text) for c in loud.candidates] == [
        (c.index, c.text) for c in quiet.candidates
    ]
    assert (loud.evidence, loud.best_cosine) == (quiet.evidence, quiet.best_cosine)


# ----------------------------------------------------------- the trace itself


def test_every_stage_reports_once_in_pipeline_order(pipeline, monkeypatch, capsys):
    monkeypatch.setenv("LOOKIN_VERBOSE", "1")

    # A question, so QueryAnalyzer routes to hybrid and both retrievers report.
    _run(pipeline, "how does asyncio gather run awaitables concurrently", _one_hot())

    names = _step_names(_trace_lines(capsys))

    assert names == PIPELINE_ORDER


def test_the_line_carries_the_settings_that_shaped_the_run(pipeline, monkeypatch, capsys):
    monkeypatch.setenv("LOOKIN_VERBOSE", "1")

    _run(pipeline, "how does asyncio gather run awaitables concurrently", _one_hot())

    settings_line = _trace_lines(capsys)[0]

    assert "step=settings" in settings_line
    assert "keyword_mode=auto" in settings_line
    assert "semantic_mode=auto" in settings_line
    # None, not dropped: "not configured" must stay distinguishable from a
    # measured zero, and this one decides candidate_k.
    assert "max_candidates=None" in settings_line


def test_abstention_explains_itself(pipeline, monkeypatch, capsys):
    monkeypatch.setenv("LOOKIN_VERBOSE", "1")

    # Semantic forced on, the way a deployment with embeddings for everything
    # runs: that is what puts a cosine in front of the gate at all. The query
    # shares not one term with the corpus, so evidence is a true zero rather
    # than the fractional IDF that "what ... the" would score as stopwords.
    outcome, _mode = _run(
        pipeline,
        "flurble glorp zzzz",
        _low_similarity_vector(),
        semantic_search_mode="on",
    )
    lines = _trace_lines(capsys)

    assert outcome.abstained is True
    assert any(
        "step=abstain" in line and f"reason={outcome.reason}" in line
        for line in lines
    )

    # The gate reports both tiers, and the numbers behind them, before the
    # early return — that is the line that turns an empty list into a reason.
    gate = [line for line in lines if "step=gate" in line][-1]
    assert "evidence=0.0000" in gate
    assert "best_cosine=0.3536" in gate
    assert "grounded=false" in gate
    assert "confident=false" in gate

    # The result line still closes the run, so the total time is reported even
    # when nothing came back.
    assert _step_names(lines)[-1] == "result"
    assert "returned=0" in lines[-1]
