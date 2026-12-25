"""Tests for the LLM judge (benchmark/judge.py). Offline: a fake judge answers instead of Nova."""

import json
from types import ModuleType

import pytest

from servers.paper import Paper


@pytest.fixture
def judge(agent: ModuleType) -> ModuleType:
    """Import the judge once the pipeline module can load (it reuses the citation finder)."""
    import importlib

    return importlib.import_module("benchmark.judge")


def paper(paper_id: str, abstract: str | None = "An abstract.") -> Paper:
    """A Paper as the independent lookup returns it."""
    return Paper(id=paper_id, title=f"Title of {paper_id}", authors=[], year=2023, venue=None,
                 abstract=abstract, url="u", source="semantic_scholar", citation_count=1)


RESOLVED = {"arXiv:1": paper("arXiv:1"), "arXiv:2": paper("arXiv:2"), "arXiv:3": paper("arXiv:3", None), "arXiv:9": None}
ANSWER = {
    "review": "RAG improves factuality [1]. It also scales well [1, 2]. No citation here. A claim [3]. Made up [4].",
    "sources": [{"n": 1, "id": "arXiv:1"}, {"n": 2, "id": "arXiv:2"}, {"n": 3, "id": "arXiv:3"}, {"n": 4, "id": "arXiv:9"}],
}


def fake(*replies: str):
    """A judge that gives these replies in turn, records each message and costs $0.001 a call."""
    seen: list[str] = []

    async def ask(system: str, message: str) -> tuple[str, float]:
        seen.append(message)
        return replies[len(seen) - 1], 0.001

    ask.seen = seen
    return ask


def verdicts(*kinds: str) -> str:
    """A judge reply with these verdicts, items 1, 2, 3…"""
    return json.dumps([{"item": i, "verdict": k, "reason": "r"} for i, k in enumerate(kinds, 1)])


def test_the_prompt_has_the_rubric(judge: ModuleType) -> None:
    for rule in ("judge only the part this paper could support", "copy the abstract's exact words", "A speedup is not a latency reduction", "never what you know", "When unsure, answer not_supported"):
        assert rule in judge.JUDGE_PROMPT


def test_pairs_are_one_per_cited_sentence_and_paper(judge: ModuleType) -> None:
    pairs = judge.claim_pairs(ANSWER)
    assert [(p["sentence"], p["n"]) for p in pairs] == [(0, 1), (1, 1), (1, 2), (3, 3), (4, 4)]
    assert pairs[0]["claim"] == "RAG improves factuality ."  # markers removed
    assert judge.claim_pairs({"review": "A [7].", "sources": []}) == []  # an [n] without a source


def test_pairs_handle_ranges(judge: ModuleType) -> None:
    answer = {"review": "Three papers agree [1–3].", "sources": [{"n": n, "id": f"arXiv:{n}"} for n in (1, 2, 3)]}
    assert [p["n"] for p in judge.claim_pairs(answer)] == [1, 2, 3]


async def test_an_answer_is_judged_and_scored(judge: ModuleType) -> None:
    ask = fake(verdicts("supported", "not_supported", "supported"))
    result = await judge.judge_answer(ANSWER, RESOLVED, ask)
    assert (result["pairs"], result["judged"], result["no_abstract"], result["unresolved"]) == (5, 3, 1, 1)
    assert result["citation_accuracy"] == 2 / 3
    assert result["faithfulness"] == 1.0  # both judged sentences have a supported paper
    assert result["verdicts"][1] == {"sentence": 1, "claim": "It also scales well .", "n": 1, "id": "arXiv:1", "verdict": "not_supported", "reason": "r"}
    assert "Item 2\nClaim: It also scales well .\nThe sentence also cites: Title of arXiv:2" in ask.seen[0]
    assert result["cost_usd"] == 0.001
    assert "Item 3" in ask.seen[0] and "Item 4" not in ask.seen[0]  # only pairs with an abstract are sent
    assert "Abstract: An abstract." in ask.seen[0]


async def test_faithfulness_needs_one_supported_paper_per_sentence(judge: ModuleType) -> None:
    result = await judge.judge_answer(ANSWER, RESOLVED, fake(verdicts("not_supported", "not_supported", "supported")))
    assert result["faithfulness"] == 0.5  # sentence 0 unbacked, sentence 1 backed by paper 2
    assert result["citation_accuracy"] == 1 / 3


async def test_a_reply_in_a_code_fence_is_read(judge: ModuleType) -> None:
    reply = "Here you go:\n```json\n" + verdicts("supported", "supported", "supported") + "\n```"
    result = await judge.judge_answer(ANSWER, RESOLVED, fake(reply))
    assert result["citation_accuracy"] == 1.0 and result["problem"] is None


async def test_a_bad_reply_is_asked_again_once(judge: ModuleType) -> None:
    ask = fake("I think they are fine.", verdicts("supported", "supported", "supported"))
    result = await judge.judge_answer(ANSWER, RESOLVED, ask)
    assert len(ask.seen) == 2 and result["judged"] == 3 and result["cost_usd"] == 0.002


async def test_two_bad_replies_leave_the_answer_unjudged_with_the_reason(judge: ModuleType) -> None:
    result = await judge.judge_answer(ANSWER, RESOLVED, fake(verdicts("supported"), "no json"))
    assert result["judged"] == 0 and result["citation_accuracy"] is None
    assert "no JSON list" in result["problem"]


async def test_nothing_to_judge_makes_no_call(judge: ModuleType) -> None:
    ask = fake()
    result = await judge.judge_answer({"review": "No citations.", "sources": []}, RESOLVED, ask)
    assert ask.seen == [] and result["citation_accuracy"] is None and result["faithfulness"] is None


def test_wrong_item_numbers_are_refused(judge: ModuleType) -> None:
    with pytest.raises(ValueError, match="one verdict for each of 2"):
        judge.parse_verdicts(verdicts("supported"), 2)
    with pytest.raises(ValueError, match="doesn't fit"):
        judge.parse_verdicts('[{"item": 1, "verdict": "maybe"}]', 1)


def test_the_judge_model_is_required(judge: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="JUDGE_MODEL"):
        judge.judge_model()
    monkeypatch.setenv("JUDGE_MODEL", "global.amazon.nova-2-lite-v1:0")
    assert judge.judge_model() == "global.amazon.nova-2-lite-v1:0"


def test_the_summary_line(judge: ModuleType) -> None:
    line = judge.summary_line({"citation_accuracy": 0.5, "faithfulness": None, "judged": 2, "pairs": 3, "no_abstract": 1, "cost_usd": 0.01})
    assert line.startswith("accuracy 0.50, faithfulness n/a · 2 of 3 pairs judged")



def test_quoted_details_in_the_reply_are_accepted(judge: ModuleType) -> None:
    reply = '[{"item": 1, "details": [{"claim": "66% latency", "abstract": "66% speedup", "match": false}], "verdict": "not_supported", "reason": "r"}]'
    assert judge.parse_verdicts(reply, 1)[0].verdict == "not_supported"


def test_each_pair_knows_the_other_papers_in_its_sentence(judge: ModuleType) -> None:
    pairs = judge.claim_pairs(ANSWER)
    assert pairs[1]["others"] == ["arXiv:2"] and pairs[2]["others"] == ["arXiv:1"] and pairs[0]["others"] == []


def test_a_sentence_with_several_markers_is_split_at_them(judge: ModuleType) -> None:
    answer = {"review": "MIRAGE improves accuracy by 18% [1]; a multi-hop benchmark shows RAG struggles [2].",
              "sources": [{"n": 1, "id": "arXiv:1"}, {"n": 2, "id": "arXiv:2"}]}
    first, second = judge.claim_pairs(answer)
    assert first["claim"] == "MIRAGE improves accuracy by 18%"
    assert second["claim"] == "a multi-hop benchmark shows RAG struggles"
    assert first["sentence_text"] == "MIRAGE improves accuracy by 18% ; a multi-hop benchmark shows RAG struggles ."
    message = judge.judge_message([first], {"arXiv:1": paper("arXiv:1")})
    assert "Whole sentence, for context:" in message


async def test_a_failed_judge_call_marks_the_answer_and_carries_on(judge: ModuleType) -> None:
    async def broken(system: str, message: str) -> tuple[str, float]:
        raise ConnectionError("Server disconnected")

    result = await judge.judge_answer(ANSWER, RESOLVED, broken)
    assert result["judged"] == 0 and result["citation_accuracy"] is None
    assert result["problem"].endswith("the judge call failed: ConnectionError")
    assert result["problem"].startswith("pairs 1-")


async def test_an_answer_is_judged_in_batches(judge: ModuleType, monkeypatch) -> None:
    """3 judgeable pairs, 2 per call: two calls, and their verdicts are put back together in order."""
    monkeypatch.setattr(judge, "JUDGE_BATCH", 2)
    ask = fake(verdicts("supported", "not_supported"), verdicts("supported"))
    result = await judge.judge_answer(ANSWER, RESOLVED, ask)
    assert len(ask.seen) == 2
    assert [v["verdict"] for v in result["verdicts"]] == ["supported", "not_supported", "supported"]
    assert result["judged"] == 3 and result["problem"] is None
    assert result["cost_usd"] == 0.002


async def test_a_failed_batch_leaves_the_others_judged(judge: ModuleType, monkeypatch) -> None:
    monkeypatch.setattr(judge, "JUDGE_BATCH", 2)
    calls = []

    async def second_fails(system: str, message: str) -> tuple[str, float]:
        calls.append(message)
        if len(calls) == 2:
            raise ConnectionError("Server disconnected")
        return verdicts("supported", "supported"), 0.001

    result = await judge.judge_answer(ANSWER, RESOLVED, second_fails)
    assert result["judged"] == 2 and result["unjudged"] == 1 and result["citation_accuracy"] == 1.0
    assert result["problem"] == "pairs 3-3: the judge call failed: ConnectionError"


async def test_a_judge_call_has_a_time_limit_and_retries(judge: ModuleType, monkeypatch) -> None:
    """A hung Bedrock call is cut off and retried, instead of waiting LiteLLM's long default."""
    seen = {}

    from types import SimpleNamespace

    async def fake_completion(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))])

    monkeypatch.setenv("JUDGE_MODEL", "deepseek.v3.2")
    monkeypatch.setattr(judge.litellm, "acompletion", fake_completion)
    monkeypatch.setattr(judge.litellm, "completion_cost", lambda **kwargs: 0.0)
    reply, _ = await judge.ask_judge("system", "message")
    assert reply == "[]"
    assert seen["timeout"] == judge.JUDGE_CALL_TIMEOUT == 120
    assert seen["num_retries"] == judge.JUDGE_CALL_RETRIES
