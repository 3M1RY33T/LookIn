"""
Multi-seed, multi-store evaluation driver.

Runs api.evaluation.run_eval over seeds and stores, plus the plain-English
questions of one split, and writes one JSON summary. Settings can be
overridden per run with ``--set key=value`` (values parsed as JSON), which is
how fusion settings were tuned without editing config.

    .venv/bin/python evals/sweep.py --stores python_docs /tmp/reingested \\
        --questions evals/questions-python-docs.json --split tune \\
        --seeds 0 1 2 3 4 --sample 60 --out evals/before-adaptive-python-docs.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api.retrieval as retrieval  # noqa: E402
from api.bm25_index import BM25Index  # noqa: E402
from api.embedder import Embedder  # noqa: E402
from api.evaluation import load_natural_questions, run_eval  # noqa: E402
from api.vectordb import VectorDB  # noqa: E402

SCORED = ("passage", "title", "signature")


def _parse_overrides(pairs):
    overrides = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        try:
            overrides[key] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key] = raw
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--stores", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--questions")
    parser.add_argument("--split", choices=("tune", "holdout"))
    parser.add_argument("--set", action="append", dest="overrides")
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    overrides = _parse_overrides(args.overrides)
    if overrides:
        original = retrieval.retrieval_settings

        def patched():
            settings = original()
            unknown = set(overrides) - set(settings)
            if unknown:
                raise SystemExit(f"unknown setting(s): {', '.join(sorted(unknown))}")
            settings.update(overrides)
            return settings

        retrieval.retrieval_settings = patched

    embedder = Embedder()
    summary = {"overrides": overrides, "split": args.split, "sample": args.sample,
               "seeds": args.seeds, "stores": {}}

    for store in args.stores:
        db = VectorDB(dim=384)
        db.load(store)
        bm25 = BM25Index()
        bm25.load(store)

        natural = None
        if args.questions:
            natural = load_natural_questions(args.questions, list(db.metadata), split=args.split)

        per_seed = {}
        p50s = []
        for seed in args.seeds:
            report = run_eval(db=db, bm25=bm25, embedder=embedder, top_k=args.top_k,
                              sample=args.sample, seed=seed)
            per_seed[seed] = report["families"]
            p50s.append(report["latency_ms"]["p50"])

        mean = {
            family: round(statistics.mean(per_seed[s][family]["recall_at_k"] for s in args.seeds), 4)
            for family in SCORED
        }
        mean["passage_containing"] = round(
            statistics.mean(per_seed[s]["passage"]["recall_containing_at_k"] for s in args.seeds), 4
        )
        mean["nonsense_abstention"] = round(
            statistics.mean(per_seed[s]["nonsense"]["abstention"] for s in args.seeds), 4
        )

        entry = {
            "chunks": len(db.texts),
            "seed0": {f: per_seed[args.seeds[0]][f]["recall_at_k"] for f in SCORED},
            "mean": mean,
            "latency_p50_ms_median": round(statistics.median(p50s), 3),
            "per_seed": per_seed,
        }

        if natural:
            report = run_eval(db=db, bm25=bm25, embedder=embedder, top_k=args.top_k,
                              questions=natural)
            entry["natural"] = report["families"]["natural"]
            entry["natural_misses"] = _misses(natural, db, bm25, embedder, args.top_k)

        summary["stores"][store] = entry
        line = {k: entry["seed0"][k] for k in SCORED}
        print(store, "seed0", line, "mean", mean, "p50", entry["latency_p50_ms_median"],
              "natural", entry.get("natural", {}).get("recall_at_k"), flush=True)

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        print("written", args.out)


def _misses(questions, db, bm25, embedder, top_k):
    """Queries of the natural family whose gold article missed the top k."""
    settings = retrieval.retrieval_settings()
    missed = []
    for question in questions:
        outcome, _ = retrieval.retrieve(question.query, top_k, db=db, bm25=bm25,
                                        embedder=embedder, cache=None, settings=settings,
                                        allow_web=False, detailed=True, verbose=False)
        if not any(c.index in question.gold for c in outcome.candidates):
            missed.append(question.query)
    return missed


if __name__ == "__main__":
    main()
