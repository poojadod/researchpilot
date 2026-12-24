"""Tests for the reviser step in agents/researchpilot/agent.py. Offline: no model is called.

Covers the reviser's prompt, when it is skipped, and final_review's checks on the revision.
"""

from types import ModuleType, SimpleNamespace
from typing import Any

from google.adk.events import Event
from google.genai import types


def source(n: int) -> dict[str, Any]:
    """One numbered paper, as rank_papers saves it in state["sources"]."""
    return {"n": n, "id": f"arXiv:2401.{n:05d}", "title": f"Paper {n}", "year": 2024, "url": f"u{n}", "abstract": "a"}


def verdict(n: int, kind: str, claim: str = "a claim") -> dict[str, Any]:
    """One verdict, as the checker returns it."""
    return {"n": n, "claim": claim, "verdict": kind, "reason": "r"}


SOURCES = [source(n) for n in (1, 2, 3)]
DRAFT_REVIEW = "Claim one [1]. Claim two [2]. Claim three [3]."


def state_with(verdicts: list[dict[str, Any]] | None, problems: list[str] | None = None) -> dict[str, Any]:
    """Session state as it is when the reviser runs."""
    return {
        "sources": SOURCES,
        "draft": {"review": DRAFT_REVIEW},
        "verdicts": {"verdicts": verdicts, "problems": problems or [], "is_error": verdicts is None, "reply": "r"},
    }


def test_the_prompt_has_the_question_and_every_rule(agent: ModuleType) -> None:
    question = Event(invocation_id="run", author="user", content=types.Content(role="user", parts=[types.Part(text="How is RAG used for code?")]))
    ctx = SimpleNamespace(invocation_id="run", session=SimpleNamespace(events=[question]))
    prompt = agent.reviser_prompt(ctx)
    assert "Question: How is RAG used for code?" in prompt
    for rule in ("- supported:", "- partial:", "- unchecked:", "- unsupported or not_found:"):
        assert rule in prompt
    assert "don't renumber the [n]" in prompt


def test_the_reviser_is_skipped_when_there_are_no_verdicts(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state=state_with(None))
    reply = agent.skip_when_nothing_to_fix(ctx, None)
    assert reply.content.parts[0].text == DRAFT_REVIEW  # unchanged, no model call


def test_the_reviser_is_skipped_when_every_claim_is_supported(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state=state_with([verdict(1, "supported"), verdict(2, "supported")]))
    assert agent.skip_when_nothing_to_fix(ctx, None).content.parts[0].text == DRAFT_REVIEW


def test_the_reviser_runs_when_something_needs_fixing(agent: ModuleType) -> None:
    for kind in ("partial", "unsupported", "not_found", "unchecked"):
        ctx = SimpleNamespace(state=state_with([verdict(1, "supported"), verdict(2, kind)]))
        assert agent.skip_when_nothing_to_fix(ctx, None) is None, kind


def test_the_reviser_runs_when_the_draft_is_too_long(agent: ModuleType) -> None:
    state = state_with([verdict(1, "supported")])
    state["draft"]["words"] = 601
    assert agent.skip_when_nothing_to_fix(SimpleNamespace(state=state), None) is None
    state["draft"]["words"] = 600
    assert agent.skip_when_nothing_to_fix(SimpleNamespace(state=state), None) is not None


def test_a_long_draft_gets_a_length_line(agent: ModuleType) -> None:
    message = agent.revision_message(DRAFT_REVIEW, [], words=685)
    assert message.endswith("Length: the review has 685 words; cut it to at most 550.")
    assert "Length:" not in agent.revision_message(DRAFT_REVIEW, [], words=600)


def test_the_prompt_explains_the_length_line(agent: ModuleType) -> None:
    question = Event(invocation_id="run", author="user", content=types.Content(role="user", parts=[types.Part(text="Q?")]))
    prompt = agent.reviser_prompt(SimpleNamespace(invocation_id="run", session=SimpleNamespace(events=[question])))
    assert "Length line" in prompt and "8 different papers" in prompt


def finish(agent: ModuleType, revised: str, verdicts: list[dict[str, Any]] | None, **extra: Any) -> dict[str, Any]:
    """Run final_review on `revised` with these verdicts."""
    return agent.final_review(SimpleNamespace(state=state_with(verdicts, **extra)), revised)


def test_a_rejected_paper_that_was_removed_passes(agent: ModuleType) -> None:
    verdicts = [verdict(1, "supported"), verdict(2, "unsupported"), verdict(3, "partial")]
    final = finish(agent, "Claim one [1]. Narrower claim three [3].", verdicts)
    assert final["review"] == "Claim one [1]. Narrower claim three [3]."
    assert final["first_draft"] == DRAFT_REVIEW
    assert [s["n"] for s in final["sources"]] == [1, 3]  # only papers still cited
    assert final["rejected_but_still_cited"] == []
    assert final["checks"]["no rejected paper still cited"] is True
    assert final["checks"]["every citation checked by the checker"] is True
    assert final["checker"]["verdicts"] == verdicts


def test_a_rejected_paper_still_cited_fails(agent: ModuleType) -> None:
    verdicts = [verdict(1, "supported"), verdict(2, "not_found")]
    final = finish(agent, DRAFT_REVIEW, verdicts)
    assert final["rejected_but_still_cited"] == [2]
    assert final["checks"]["no rejected paper still cited"] is False


def test_a_paper_with_one_good_claim_may_stay_cited(agent: ModuleType) -> None:
    """Only the bad claim goes; a paper that also supports another claim isn't rejected."""
    verdicts = [verdict(2, "supported", "claim two"), verdict(2, "unsupported", "another claim")]
    final = finish(agent, DRAFT_REVIEW, verdicts)
    assert final["checks"]["no rejected paper still cited"] is True


def test_without_verdicts_the_review_is_unchanged_and_marked_unchecked(agent: ModuleType) -> None:
    final = finish(agent, DRAFT_REVIEW, None)
    assert final["review"] == DRAFT_REVIEW
    assert final["checks"]["every citation checked by the checker"] is False
    assert final["checks"]["no rejected paper still cited"] is True  # nothing was rejected


def test_problems_in_the_report_mean_not_fully_checked(agent: ModuleType) -> None:
    final = finish(agent, DRAFT_REVIEW, [verdict(1, "supported")], problems=["no verdict for [2]"])
    assert final["checks"]["every citation checked by the checker"] is False


def test_the_revision_is_checked_like_the_draft(agent: ModuleType) -> None:
    final = finish(agent, "Claim one [1]. A made-up one [9].", [verdict(1, "supported")])
    assert final["unknown_citations"] == [9]
    assert final["checks"]["every [n] is a paper we found"] is False
    assert final["words"] == 5  # "Claim one. A made-up one.": no [n], no stray "."


def test_punctuation_left_by_a_removed_marker_isnt_a_word(agent: ModuleType) -> None:
    """ "helps [1], [2]; it scales [3]." used to count ",", ";" and "." as words."""
    final = finish(agent, "RAG helps [1], [2]; it scales [3].", [verdict(1, "supported")])
    assert final["words"] == 4


def test_count_words_skips_markers_and_stray_punctuation(agent: ModuleType) -> None:
    assert agent.count_words("RAG helps [1], [2]; it scales [3-5].") == 4
    assert agent.count_words("") == 0


def test_with_no_verdicts_the_reviser_is_told_to_leave_claims_alone(agent: ModuleType) -> None:
    """An empty claim list once made gpt-oss soften every claim with "may"."""
    message = agent.revision_message(DRAFT_REVIEW, [], words=685)
    assert agent.NO_VERDICTS in message and "Length:" in message
    assert "If there are no checked claims, change no claim's wording" in agent.REVISER_PROMPT


def test_an_empty_revision_keeps_the_draft(agent: ModuleType) -> None:
    """gpt-oss can spend its whole reply on thinking; the draft is kept instead of an empty review."""
    final = finish(agent, "  \n", None)
    assert final["review"] == DRAFT_REVIEW and final["papers_cited"] == 3


def test_the_writer_and_reviser_have_room_to_think(agent: ModuleType) -> None:
    assert agent.WRITER_REPLY_TOKENS == agent.REVISER_REPLY_TOKENS == 8192


def long_review(sentences: int, papers: int = 9) -> str:
    """A review of `sentences` 20-word sentences, citing papers 1..papers in turn."""
    words = " ".join(["word"] * 19)
    return " ".join(f"{words} claim [{(i % papers) + 1}]." for i in range(sentences))


def length_state(verdicts: list[dict[str, Any]] | None = None, kept: str | None = None) -> dict[str, Any]:
    state = state_with(verdicts) | {"sources": [source(n) for n in range(1, 11)], "draft": {"review": long_review(35)}}
    return state | ({"kept_review": kept} if kept else {})


def test_a_long_review_gets_the_exact_number_of_words_to_remove(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state=length_state())
    message = agent.length_check(ctx, long_review(34))  # 680 words
    assert ctx.state["needs_cut"] is True
    assert message.endswith("Length: the review has 680 words; remove at least 130 words, so it has at most 550.")


def test_a_short_enough_review_skips_the_cutter_at_no_cost(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state=length_state())
    agent.length_check(ctx, long_review(25))  # 500 words
    assert ctx.state["needs_cut"] is False
    reply = agent.skip_when_short_enough(ctx, None)
    assert reply.content.parts[0].text == long_review(25)


def test_a_cut_too_far_keeps_the_version_before(agent: ModuleType) -> None:
    """q27 went from 707 words to 360: a cutter's version under 400 words or 8 papers is dropped."""
    ctx = SimpleNamespace(state=length_state(kept=long_review(32)))
    assert agent.choose_review(ctx, long_review(15)) == long_review(32)  # 300 words: too few
    assert agent.choose_review(ctx, long_review(25, papers=5)) == long_review(32)  # 5 papers: too few
    assert agent.choose_review(ctx, long_review(26)) == long_review(26)  # 520 words, 9 papers: kept


def test_a_reviser_that_cut_too_far_for_length_starts_again_from_the_draft(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state=length_state())
    assert agent.choose_review(ctx, long_review(15)) == long_review(35)
    # With verdicts, removing rejected claims may shorten it legitimately: kept.
    ctx = SimpleNamespace(state=length_state(verdicts=[verdict(1, "unsupported")]))
    assert agent.choose_review(ctx, long_review(15)) == long_review(15)


def test_the_cutter_is_told_to_remove_whole_sentences(agent: ModuleType) -> None:
    prompt = agent.cutter_1.instruction
    assert "Remove whole sentences" in prompt and "8 different papers" in prompt
    assert agent.cutter_1.before_model_callback is agent.skip_when_short_enough
