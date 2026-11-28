"""Retrieval eval: does the right mail reach the top results? No LLM, runs in milliseconds.

The answer eval (run_eval.py) grades final answers, so a wrong answer can't say whether the
search missed the mail or the model misread it. The Swiggy bug was the first kind: the
rejection never reached the top 5. This eval measures search alone, over the mock inbox,
for the queries in evals/retrieval_cases.json:

    recall@k  share of a query's relevant mails that appear in the top k   (averaged)
    hit@k     share of queries with at least one relevant mail in the top k
    MRR       mean of 1 / rank of the first relevant mail (0 if none in the top 10)

It compares three rankers: Mosaic's (IDF weights, per-word coverage, stemming and domain query
expansion), the same without stemming and expansion ("exact words"), and the plain "count the
matching words" ranker that came first. On three sets: queries the model really sent;
paraphrases whose words differ from the mail's (the known weakness of lexical search, and the
set the expansion list was written against); and held-out queries written before stemming and
expansion existed and never used to tune them, which show whether the gains generalise.

    .venv/bin/python evals/retrieval_eval.py            # summary table
    .venv/bin/python evals/retrieval_eval.py --misses   # also list every query that missed
"""

import argparse
import json
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `python evals/retrieval_eval.py` can import the app modules

import tools  # noqa: E402

CASES_FILE = Path(__file__).parent / "retrieval_cases.json"
Ranker = Callable[[str, list[dict], int], list[dict]]


def word_count_rank(query: str, mails: list[dict], max_results: int) -> list[dict]:
    """The ranker Mosaic used before the IDF fix: one point per matching word, newest first on ties."""
    query_words = tools.words(query)
    scored = []
    for mail in mails:
        score = len(query_words & tools.words(f"{mail['from']} {mail['subject']} {mail['body']}"))
        if score:
            scored.append((score, datetime.fromisoformat(mail["date"]), mail))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [mail for _, _, mail in scored[:max_results]]


def exact_words_rank(query: str, mails: list[dict], max_results: int) -> list[dict]:
    """Mosaic's ranker without stemming and query expansion (what it was before they were added)."""
    saved = tools.term, tools.RELATED_TERMS
    tools.term, tools.RELATED_TERMS = (lambda word: word), {}
    try:
        return tools.rank(query, mails, max_results)
    finally:
        tools.term, tools.RELATED_TERMS = saved


RANKERS: dict[str, Ranker] = {
    "mosaic": tools.rank,
    "exact words": exact_words_rank,
    "word count": word_count_rank,
}


def evaluate(ranker: Ranker, cases: list[dict], k: int = 5) -> dict:
    """Score one ranker on one set of cases. Returns the averages and the per-query misses."""
    recalls, hits, reciprocal_ranks, misses = [], [], [], []
    for case in cases:
        relevant = set(case["relevant"])
        # Recall is taken from a search for exactly k results, as the agent asks for them: the
        # ranker's coverage slots depend on how many results there are, so the top k of a
        # longer list isn't what the agent sees. MRR looks further, at a search for 10.
        top_k = [mail["id"] for mail in ranker(case["query"], tools.EMAILS, k)]
        ranked = [mail["id"] for mail in ranker(case["query"], tools.EMAILS, 10)]
        found = relevant & set(top_k)
        recalls.append(len(found) / len(relevant))
        hits.append(bool(found))
        first = next((i for i, mail_id in enumerate(ranked, start=1) if mail_id in relevant), None)
        reciprocal_ranks.append(1 / first if first else 0.0)
        if found != relevant:
            misses.append({"query": case["query"], "missing": sorted(relevant - found), f"top_{k}": top_k})
    n = len(cases)
    return {
        f"recall@{k}": round(sum(recalls) / n, 3),
        f"hit@{k}": round(sum(hits) / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "queries": n,
        "misses": misses,
    }


def load_cases() -> dict[str, list[dict]]:
    data = json.loads(CASES_FILE.read_text())
    return {name: cases for name, cases in data.items() if not name.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score email search on the retrieval eval set.")
    parser.add_argument("--k", type=int, default=5, help="cut-off for recall@k and hit@k (default 5)")
    parser.add_argument("--misses", action="store_true", help="list the queries each ranker missed")
    args = parser.parse_args()

    sets = load_cases()
    print(f"{'set':12} {'ranker':14} {'queries':>7} {f'recall@{args.k}':>9} {f'hit@{args.k}':>6} {'MRR':>6}")
    for set_name, cases in sets.items():
        for ranker_name, ranker in RANKERS.items():
            result = evaluate(ranker, cases, args.k)
            print(f"{set_name:12} {ranker_name:14} {result['queries']:>7} {result[f'recall@{args.k}']:>9.1%} "
                  f"{result[f'hit@{args.k}']:>6.0%} {result['mrr']:>6.2f}")
            if args.misses:
                for miss in result["misses"]:
                    print(f"{'':28}miss: {miss['query']!r} lacks {miss['missing']}")


if __name__ == "__main__":
    main()
