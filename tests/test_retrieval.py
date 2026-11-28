"""Tests for stemming, query expansion, and the retrieval eval used as a regression gate."""

import pytest

import tools
from evals import retrieval_eval

SETS = retrieval_eval.load_cases()


def top_ids(query: str, k: int = 5) -> list[str]:
    return [mail["id"] for mail in tools.search_emails(query, k)]


@pytest.mark.parametrize("variant", ["rejected", "rejection", "rejects"])
def test_word_variants_share_a_term(variant):
    assert tools.term(variant) == "reject"


def test_short_words_and_double_s_are_left_alone():
    assert [tools.term(w) for w in ("os", "cn", "26", "ml")] == ["os", "cn", "26", "ml"]
    assert tools.term("class") == "class"  # not "clas": a double s isn't a plural


def test_a_rejection_search_finds_mails_that_never_say_rejected():
    """Swiggy says "not to move forward", Zomato "not be proceeding", Groww "we regret"."""
    assert {"msg_005", "msg_010", "msg_017"} <= set(top_ids("rejection"))


def test_an_exact_word_outranks_a_related_one():
    results = top_ids("test", k=10)
    assert results.index("msg_030") < results.index("msg_015")  # "online test" before "quiz"


def test_related_words_never_take_a_coverage_slot():
    # "submission" pulls in "submit" at half weight, but only the student's own words get
    # guaranteed slots; the exact match for "lab" must still be there.
    assert "msg_014" in top_ids("lab submission")


def test_search_words_puts_the_students_words_first():
    assert tools.search_words("Rejection") == ["rejection", "forward", "proceeding", "regret", "unfortunately"]
    assert tools.search_words("razorpay interview") == ["interview", "razorpay"]


# ---- the retrieval eval as a regression gate (no LLM, milliseconds) ----

def test_every_observed_query_finds_its_mails():
    """Queries the model really sent. A change to ranking that loses any of them fails here."""
    result = retrieval_eval.evaluate(tools.rank, SETS["observed"])
    assert result["recall@5"] == 1.0, result["misses"]


def test_held_out_queries_stay_above_their_baseline():
    """Written before stemming and expansion existed, so they guard against overfitting."""
    assert retrieval_eval.evaluate(tools.rank, SETS["heldout"])["recall@5"] >= 0.9


@pytest.mark.parametrize("set_name", sorted(SETS))
def test_mosaic_ranker_never_does_worse_than_exact_words(set_name):
    mosaic = retrieval_eval.evaluate(tools.rank, SETS[set_name])
    exact = retrieval_eval.evaluate(retrieval_eval.exact_words_rank, SETS[set_name])
    assert mosaic["recall@5"] >= exact["recall@5"]


def test_the_exact_words_variant_restores_the_module():
    retrieval_eval.exact_words_rank("rejection", tools.EMAILS, 5)
    assert tools.term("rejected") == "reject" and tools.RELATED_TERMS  # patched values were put back
