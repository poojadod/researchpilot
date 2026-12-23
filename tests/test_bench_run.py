"""Tests for the benchmark runner and the judge calibration (benchmark/run.py, benchmark/calibrate.py). Offline."""

import json
from pathlib import Path
from types import ModuleType

import pytest

from benchmark import run as bench_run
from benchmark.score import load_questions


def test_each_agent_maps_to_its_model_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for role, value in (("SEARCH_MODEL", "s"), ("WRITER_MODEL", "w"), ("BASELINE_MODEL", "b")):
        monkeypatch.setenv(role, value)
    assert bench_run.model_for("search_2") == "s"
    assert bench_run.model_for("writer") == "w"
    assert bench_run.model_for("single_agent") == "b"
    assert bench_run.model_for("rank_papers") is None  # Python steps cost nothing


def test_gpt_oss_tokens_have_a_price() -> None:
    assert bench_run.token_cost("openai.gpt-oss-120b-1:0", 1_000_000, 1_000_000) > 0
    assert bench_run.token_cost("no-such-model", 1000, 1000) == 0.0


def test_questions_are_picked_by_id_or_all() -> None:
    questions = load_questions()
    assert [q["id"] for q in bench_run.pick(questions, "q08,q05")] == ["q05", "q08"]
    assert len(bench_run.pick(questions, "all")) == 30
    with pytest.raises(SystemExit, match="q99"):
        bench_run.pick(questions, "q99")


def test_a_result_is_saved_per_system_and_question(tmp_path: Path) -> None:
    path = bench_run.save({"system": "baseline", "question": "q05", "answer": {"review": "r"}}, tmp_path)
    assert path == tmp_path / "baseline" / "q05.json"
    assert json.loads(path.read_text())["answer"] == {"review": "r"}


@pytest.fixture
def calibrate(agent: ModuleType) -> ModuleType:
    """Import calibrate once the pipeline module can load (the judge reuses its citation finder)."""
    import importlib

    return importlib.import_module("benchmark.calibrate")


def answers(system: str, n: int) -> tuple[str, str, dict]:
    """One saved answer citing papers 1..n, one sentence each."""
    review = " ".join(f"Claim {i} [{i}]." for i in range(1, n + 1))
    return (system, "q05", {"review": review, "sources": [{"n": i, "id": f"{system}:{i}"} for i in range(1, n + 1)]})


def test_pairs_alternate_systems_skip_missing_abstracts_and_repeat_the_same(calibrate: ModuleType) -> None:
    saved = [answers("baseline", 30), answers("pipeline", 30)]
    abstracts = {f"{s}:{i}": ("an abstract" if i != 3 else None) for s in ("baseline", "pipeline") for i in range(1, 31)}
    first = calibrate.sample_pairs(saved, abstracts, how_many=10)
    again = calibrate.sample_pairs(saved, abstracts, how_many=10)
    assert first == again  # fixed seed
    assert [p["system"] for p in first] == ["baseline", "pipeline"] * 5
    assert all(not p["id"].endswith(":3") for p in first)  # no abstract, never picked
    assert [p["pair"] for p in first[:3]] == ["p01", "p02", "p03"]
    assert set(first[0]) == {"pair", "system", "question", "claim", "sentence_text", "id", "others"}  # no abstract stored


def test_agreement_and_kappa(calibrate: ModuleType) -> None:
    labels = {"p1": True, "p2": True, "p3": False, "p4": False}
    judge = {"p1": True, "p2": False, "p3": False, "p4": False}
    result = calibrate.agreement(labels, judge)
    assert result["agreement"] == 0.75
    assert result["kappa"] == pytest.approx(0.5)  # chance 0.5, so (0.75 - 0.5) / 0.5
    assert result["you_yes_judge_no"] == 1 and result["disagreements"] == ["p2"]


def test_kappa_is_none_when_chance_explains_everything(calibrate: ModuleType) -> None:
    result = calibrate.agreement({"p1": True, "p2": True}, {"p1": True, "p2": True})
    assert result["agreement"] == 1.0 and result["kappa"] is None


async def test_pairs_are_judged_in_batches(calibrate: ModuleType) -> None:
    pairs = [{"pair": f"p{i:02d}", "claim": f"Claim {i}", "id": f"x:{i}"} for i in range(1, 13)]
    calls = []

    async def ask(system: str, message: str) -> tuple[str, float]:
        count = message.count("Item ")
        calls.append(count)
        return json.dumps([{"item": i, "verdict": "supported" if i % 2 else "not_supported", "reason": "r"} for i in range(1, count + 1)]), 0.01

    verdicts, cost = await calibrate.judge_pairs(pairs, {p["id"]: "abs" for p in pairs}, {}, ask, batch=10)
    assert calls == [10, 2] and cost == pytest.approx(0.02)
    assert verdicts["p01"]["supported"] is True and verdicts["p02"]["supported"] is False
    assert verdicts["p11"]["supported"] is True  # item 1 of the second call


async def test_a_crashed_question_is_tried_twice_then_saved_as_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    tries = []

    async def crash(system: str, root_agent: object, question: dict) -> dict:
        tries.append(1)
        raise ValueError("not a plan")

    monkeypatch.setattr(bench_run, "run_one", crash)
    result = await bench_run.run_safely("pipeline", None, {"id": "q26"})
    assert len(tries) == bench_run.QUESTION_ATTEMPTS == 2
    assert result["question"] == "q26" and result["answer"] is None and result["attempts"] == 2
    assert result["error"] == "ValueError: not a plan"


async def test_an_empty_answer_runs_again_and_both_attempts_are_paid_for(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([{"review": "", "words": 0}, {"review": "A review.", "words": 500}])

    async def run(system: str, root_agent: object, question: dict) -> dict:
        return {"system": system, "question": question["id"], "seconds": 10.0, "tokens_in": 100,
                "tokens_out": 50, "cost_usd": 0.01, "answer": next(answers)}

    monkeypatch.setattr(bench_run, "run_one", run)
    result = await bench_run.run_safely("pipeline", None, {"id": "q04"})
    assert result["answer"]["words"] == 500 and result["attempts"] == 2
    assert result["cost_usd"] == 0.02 and result["seconds"] == 20.0 and result["tokens_in"] == 200
