"""
Tests for the loaded 'natural' family and the any-chunk-containing passage number.
"""

import json

import pytest

import api.config as cfg
from api.evaluation import (
    FAMILIES,
    Question,
    load_natural_questions,
    render,
    run_eval,
)

from test_evaluation import META, TEXTS, OracleDB, StubEmbedder


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CONFIG_FILE", str(tmp_path / "cfg.json"))
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".lookin_config.key")
    return tmp_path


def _write(tmp_path, entries):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": entries}))
    return str(path)


def test_natural_family_is_not_a_generated_family():
    assert "natural" not in FAMILIES


def test_titles_resolve_to_every_chunk_of_the_article(tmp_path):
    path = _write(
        tmp_path,
        [
            {"query": "how do I slow down a fast writer", "titles": ["asyncio backpressure"], "split": "tune"},
            {"query": "which flowers keep pests off tomatoes", "title": "garden beds", "split": "holdout"},
            {"query": "merge two rankings", "titles": ["rank fusion", "garden beds"], "split": "tune"},
        ],
    )
    questions = load_natural_questions(path, META)
    assert [q.family for q in questions] == ["natural"] * 3
    assert questions[0].gold == {0, 1}
    assert questions[1].gold == {2, 3}
    assert questions[2].gold == {2, 3, 4, 5}


def test_split_filters_questions(tmp_path):
    path = _write(
        tmp_path,
        [
            {"query": "a", "title": "garden beds", "split": "tune"},
            {"query": "b", "title": "rank fusion", "split": "holdout"},
        ],
    )
    assert [q.query for q in load_natural_questions(path, META, split="tune")] == ["a"]
    assert [q.query for q in load_natural_questions(path, META, split="holdout")] == ["b"]


def test_unknown_title_fails_loudly(tmp_path):
    path = _write(tmp_path, [{"query": "x", "title": "no such article"}])
    with pytest.raises(ValueError, match="no such article"):
        load_natural_questions(path, META)


def test_natural_family_is_scored_and_rendered(isolated_config):
    question = Question(family="natural", query="slow a fast producer", gold={0, 1})
    report = run_eval(
        db=OracleDB(TEXTS, META, order=[3, 1]),
        bm25=None,
        embedder=StubEmbedder(),
        top_k=3,
        questions=[question],
    )
    stats = report["families"]["natural"]
    assert stats["n"] == 1
    assert stats["recall_at_k"] == 1.0
    assert stats["mrr"] == pytest.approx(0.5)
    assert "natural" in render(report)


def test_passage_containing_counts_an_overlapping_neighbour(isolated_config):
    """
    Two chunks share the span (as overlapping chunks do). Retrieving the
    neighbour is a strict miss but a containing hit.
    """
    span = "the transport write buffer drops below"
    texts = [
        "drain blocks until the transport write buffer drops below the low mark",
        "until the transport write  buffer drops below the low water mark it waits",
        "garden beds warm earlier in spring",
    ]
    meta = [{"article_title": "a"}, {"article_title": "a"}, {"article_title": "b"}]
    question = Question(family="passage", query=span, gold={0})

    report = run_eval(
        db=OracleDB(texts, meta, order=[1, 2]),
        bm25=None,
        embedder=StubEmbedder(),
        top_k=2,
        questions=[question],
    )
    stats = report["families"]["passage"]
    assert stats["recall_at_k"] == 0.0
    assert stats["recall_containing_at_k"] == 1.0
    assert "contains the span" in render(report)


def test_passage_containing_is_zero_when_no_chunk_holds_the_span(isolated_config):
    question = Question(family="passage", query="the transport write buffer", gold={1})
    report = run_eval(
        db=OracleDB(TEXTS, META, order=[2, 3]),
        bm25=None,
        embedder=StubEmbedder(),
        top_k=2,
        questions=[question],
    )
    assert report["families"]["passage"]["recall_containing_at_k"] == 0.0
