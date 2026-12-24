"""Tests for the search step in agents/researchpilot/agent.py. Offline.

Covers the search agents' prompt, finding the papers search_scholar returned, the
ranking (rank), and the Workflow's shape. The `agent` fixture (in conftest.py) imports
agent.py with made-up model names; no model and no API is called.
"""

from types import ModuleType, SimpleNamespace
from typing import Any

from google.adk.events import Event
from google.genai import types

THIS_YEAR = 2026

PLAN = {
    "topic": "retrieval augmented generation",
    "subtopics": [
        {"title": "Retrieval for code", "queries": ["code retrieval", "rag code generation"]},
        {"title": "Evaluating RAG", "queries": ["rag benchmark", "rag evaluation"]},
        {"title": "Long context", "queries": ["long context", "long context rag"]},
    ]
}


def paper(n: int, citations: int | None, year: int = 2020) -> dict[str, Any]:
    """A paper with only the fields ranking looks at."""
    return {"id": f"arXiv:2401.{n:05d}", "title": f"Paper {n}", "citation_count": citations, "year": year}


def by_id(*papers: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Papers keyed by id, as found_papers returns them."""
    return {p["id"]: p for p in papers}


def search_event(run: str, author: str, papers: list[dict[str, Any]], tool: str = "search_scholar") -> Event:
    """A session event holding one search result, as ADK stores it."""
    response = types.FunctionResponse(name=tool, response={"result": papers})
    return Event(
        invocation_id=run,
        author=author,
        content=types.Content(role="user", parts=[types.Part(function_response=response)]),
    )


def user_message(run: str, text: str) -> Event:
    """A session event holding a message from the user (or a step's input, which ADK also files as "user")."""
    return Event(
        invocation_id=run,
        author="user",
        content=types.Content(role="user", parts=[types.Part(text=text)]),
    )


# --- The prompt ---------------------------------------------------------------------


def test_each_search_agent_gets_the_question_and_its_own_subtopic(agent: ModuleType) -> None:
    ctx = SimpleNamespace(
        state={"plan": PLAN},
        invocation_id="run",
        session=SimpleNamespace(events=[user_message("run", "How is RAG used for code? ")]),
    )
    prompt = agent.search_prompt(2)(ctx)
    assert "Question: How is RAG used for code?\n" in prompt
    assert "Subtopic: Evaluating RAG" in prompt
    assert 'Queries: "rag benchmark", "rag evaluation"' in prompt
    assert "Goal: the 8 papers most relevant" in prompt
    assert "at most 2 more times" in prompt
    assert "Use max_results 10 for every search." in prompt
    assert "Retrieval for code" not in prompt


# --- Finding the papers search_scholar returned --------------------------------------


def test_the_question_is_the_first_user_message_of_this_run(agent: ModuleType) -> None:
    events = [
        user_message("earlier-run", "An earlier question"),
        user_message("run", "The question"),
        user_message("run", '{"subtopics": []}'),  # a step's input, filed later as "user"
    ]
    ctx = SimpleNamespace(invocation_id="run", session=SimpleNamespace(events=events))
    assert agent.the_question(ctx) == "The question"


def test_papers_are_read_from_the_structured_copy(agent: ModuleType) -> None:
    assert agent.papers_in_result({"result": [paper(1, 5)]}) == [paper(1, 5)]


def test_papers_are_read_from_a_full_mcp_result_too(agent: ModuleType) -> None:
    full = {"content": [], "structuredContent": {"result": [paper(1, 5)]}, "isError": False}
    assert agent.papers_in_result(full) == [paper(1, 5)]


def test_an_error_result_has_no_papers(agent: ModuleType) -> None:
    error = {"content": [{"type": "text", "text": "Semantic Scholar is busy"}], "isError": True}
    assert agent.papers_in_result(error) == []


def test_only_this_runs_results_for_this_agent_count(agent: ModuleType) -> None:
    events = [
        search_event("run-2", "search_1", [paper(1, 5), paper(2, 7)]),
        search_event("run-1", "search_1", [paper(3, 9)]),  # an earlier question
        search_event("run-2", "search_2", [paper(4, 9)]),  # a sibling agent
    ]
    ctx = SimpleNamespace(invocation_id="run-2", session=SimpleNamespace(events=events))
    assert set(agent.found_papers(ctx, "search_1")) == {paper(1, 0)["id"], paper(2, 0)["id"]}


# --- The guard: both planned queries before the answer --------------------------------


def searched(run: str, author: str, query: str) -> Event:
    """A session event in which the model asked for one search_scholar call."""
    call = types.FunctionCall(name="search_scholar", args={"query": query})
    return Event(
        invocation_id=run,
        author=author,
        content=types.Content(role="model", parts=[types.Part(function_call=call)]),
    )


def sent_back(run: str, author: str) -> Event:
    """A session event holding one of the guard's earlier "Not finished" answers."""
    response = types.FunctionResponse(
        name="set_model_response", response={"error": "Not finished: you haven't searched..."}
    )
    return Event(
        invocation_id=run,
        author=author,
        content=types.Content(role="user", parts=[types.Part(function_response=response)]),
    )


def guard_says(agent: ModuleType, tool_name: str, events: list[Event]) -> dict[str, str] | None:
    """Run search agent 2's guard on one tool call, with the given session events."""
    tool_context = SimpleNamespace(
        state={"plan": PLAN},
        agent_name="search_2",
        invocation_id="run",
        session=SimpleNamespace(events=events),
    )
    return agent.search_rules(2)(SimpleNamespace(name=tool_name), {}, tool_context)


def test_the_guard_lets_searches_through(agent: ModuleType) -> None:
    assert guard_says(agent, "search_scholar", []) is None


def test_the_guard_refuses_other_tools(agent: ModuleType) -> None:
    answer = guard_says(agent, "get_scholar_papers", [])
    assert answer == {"error": "Use only search_scholar and set_model_response here, not get_scholar_papers."}


def test_a_fifth_search_is_refused(agent: ModuleType) -> None:
    four = [search_event("run", "search_2", []) for _ in range(4)]
    assert guard_says(agent, "search_scholar", four[:3]) is None
    answer = guard_says(agent, "search_scholar", four)
    assert answer is not None and answer["error"].startswith("Search limit reached")


def test_an_answer_before_both_planned_searches_is_sent_back(agent: ModuleType) -> None:
    answer = guard_says(agent, "set_model_response", [searched("run", "search_2", "rag benchmark")])
    assert answer is not None
    assert answer["error"].startswith("Not finished")
    assert '"rag evaluation"' in answer["error"]
    assert '"rag benchmark"' not in answer["error"]


def test_an_answer_after_both_planned_searches_is_accepted(agent: ModuleType) -> None:
    events = [
        searched("run", "search_2", "rag benchmark"),
        searched("run", "search_2", "  RAG   Evaluation "),  # case and spaces don't matter
    ]
    assert guard_says(agent, "set_model_response", events) is None


def test_a_search_with_all_the_planned_words_and_more_counts(agent: ModuleType) -> None:
    events = [
        searched("run", "search_2", "rag benchmark"),
        searched("run", "search_2", "rag evaluation for code"),
    ]
    assert guard_says(agent, "set_model_response", events) is None


def test_a_search_missing_a_planned_word_doesnt_count(agent: ModuleType) -> None:
    events = [searched("run", "search_2", "rag benchmark"), searched("run", "search_2", "evaluation")]
    assert guard_says(agent, "set_model_response", events) is not None


def test_searches_by_a_sibling_or_an_earlier_run_dont_count(agent: ModuleType) -> None:
    events = [
        searched("run", "search_2", "rag benchmark"),
        searched("run", "search_1", "rag evaluation"),
        searched("earlier-run", "search_2", "rag evaluation"),
    ]
    assert guard_says(agent, "set_model_response", events) is not None


def test_after_2_send_backs_the_answer_is_accepted(agent: ModuleType) -> None:
    events = [searched("run", "search_2", "rag benchmark"), sent_back("run", "search_2")]
    assert guard_says(agent, "set_model_response", events) is not None
    events.append(sent_back("run", "search_2"))
    assert guard_says(agent, "set_model_response", events) is None


# --- The guard: no repeated search (step 5.6) ------------------------------------------


def ran(author: str, query: str, call_id: str, tool: str = "search_scholar", answer: dict[str, Any] | None = None) -> list[Event]:
    """The two session events of one search that ran: the model's call, then its result.

    ADK gives the result the call's id. `answer` is the result; default: no papers.
    """
    arg = "topic" if tool == "search_scholar_classics" else "query"
    call = types.FunctionCall(id=call_id, name=tool, args={arg: query})
    response = types.FunctionResponse(id=call_id, name=tool, response=answer or {"result": []})
    return [
        Event(invocation_id="run", author=author, content=types.Content(role="model", parts=[types.Part(function_call=call)])),
        Event(invocation_id="run", author=author, content=types.Content(role="user", parts=[types.Part(function_response=response)])),
    ]


def search_guard_says(agent: ModuleType, query: str, events: list[Event]) -> dict[str, str] | None:
    """Run search agent 2's guard on a search_scholar call for `query`."""
    tool_context = SimpleNamespace(state={"plan": PLAN}, agent_name="search_2", invocation_id="run", session=SimpleNamespace(events=events))
    return agent.search_rules(2)(SimpleNamespace(name="search_scholar"), {"query": query}, tool_context)


def test_the_same_search_again_is_refused(agent: ModuleType) -> None:
    answer = search_guard_says(agent, "  RAG   Benchmark ", ran("search_2", "rag benchmark", "a"))
    assert answer is not None
    assert answer["error"].startswith(agent.ALREADY_SEARCHED)
    assert '"RAG   Benchmark"' in answer["error"]


def test_a_search_with_different_words_is_not_a_repeat(agent: ModuleType) -> None:
    assert search_guard_says(agent, "rag benchmark code", ran("search_2", "rag benchmark", "a")) is None


def test_the_call_being_checked_is_not_a_repeat_of_itself(agent: ModuleType) -> None:
    """ADK saves the model's call before running the tool, so the call is already in the history."""
    being_checked = ran("search_2", "rag benchmark", "a")[:1]  # the call, with no result yet
    assert search_guard_says(agent, "rag benchmark", being_checked) is None


def test_repeats_by_a_sibling_agent_dont_count(agent: ModuleType) -> None:
    assert search_guard_says(agent, "rag benchmark", ran("search_1", "rag benchmark", "a")) is None


def test_a_refused_repeat_doesnt_count_toward_the_limit(agent: ModuleType) -> None:
    events = ran("search_2", "one", "a") + ran("search_2", "two", "b") + ran("search_2", "three", "c")
    refusal = {"error": f"{agent.ALREADY_SEARCHED}: you already searched for ..."}
    events += ran("search_2", "one", "d", answer=refusal) + ran("search_2", "two", "e", answer=refusal)
    assert search_guard_says(agent, "four", events) is None  # 3 ran, so a 4th may run
    events += ran("search_2", "four", "f")
    answer = search_guard_says(agent, "five", events)
    assert answer is not None and answer["error"].startswith("Search limit reached: you have made 4 searches")


def test_the_foundations_agent_cant_repeat_a_classics_search(agent: ModuleType) -> None:
    events = ran("search_foundations", "GLUE benchmark", "a", tool="search_scholar_classics")
    tool_context = SimpleNamespace(state={"plan": PLAN}, agent_name="search_foundations", invocation_id="run", session=SimpleNamespace(events=events))
    guard = agent.search_rules(agent.FOUNDATIONS_JOB)
    answer = guard(SimpleNamespace(name="search_scholar_classics"), {"topic": "GLUE benchmark"}, tool_context)
    assert answer is not None and answer["error"].startswith(agent.ALREADY_SEARCHED)
    other = guard(SimpleNamespace(name="search_scholar_classics"), {"topic": "GLUE multi-task benchmark"}, tool_context)
    assert other is None


def model_reply(run: str, author: str) -> Event:
    """A session event holding one model reply."""
    return Event(
        invocation_id=run,
        author=author,
        content=types.Content(role="model", parts=[types.Part(text="thinking...")]),
    )


def test_an_agent_under_the_model_call_limit_carries_on(agent: ModuleType) -> None:
    events = [model_reply("run", "search_2") for _ in range(7)]
    ctx = SimpleNamespace(agent_name="search_2", invocation_id="run", session=SimpleNamespace(events=events))
    assert agent.stop_when_too_long(ctx, None) is None


def test_at_the_limit_an_agent_hands_in_every_paper_it_found(agent: ModuleType) -> None:
    events = [search_event("run", "search_2", [paper(1, 5), paper(2, 9)])]
    events += [model_reply("run", "search_2") for _ in range(8)]
    events.append(model_reply("run", "search_1"))  # a sibling's reply doesn't count
    ctx = SimpleNamespace(agent_name="search_2", invocation_id="run", session=SimpleNamespace(events=events))
    reply = agent.stop_when_too_long(ctx, None)
    assert reply.content.parts[0].text == '{"ids": ["arXiv:2401.00001", "arXiv:2401.00002"]}'


# --- Ranking ------------------------------------------------------------------------


def test_an_id_the_search_never_returned_is_dropped(agent: ModuleType) -> None:
    kept, dropped = agent.rank(["arXiv:2401.00001", "arXiv:9999.99999"], by_id(paper(1, 5)), THIS_YEAR)
    assert [p["id"] for p in kept] == ["arXiv:2401.00001"]
    assert dropped == ["arXiv:9999.99999"]


def test_papers_are_sorted_most_cited_first(agent: ModuleType) -> None:
    found = by_id(paper(1, 10), paper(2, 300), paper(3, 45))
    kept, _ = agent.rank(list(found), found, THIS_YEAR)
    assert [p["citation_count"] for p in kept] == [300, 45, 10]


def test_only_the_top_5_are_kept(agent: ModuleType) -> None:
    found = by_id(*(paper(n, n * 10) for n in range(1, 9)))
    kept, _ = agent.rank(list(found), found, THIS_YEAR)
    assert [p["citation_count"] for p in kept] == [80, 70, 60, 50, 40]


def test_the_most_cited_recent_paper_is_added_when_the_top_5_are_all_old(agent: ModuleType) -> None:
    old = [paper(n, 100 + n) for n in range(1, 6)]
    recent = [paper(6, 3, year=THIS_YEAR), paper(7, 8, year=THIS_YEAR - 1), paper(8, 50, year=THIS_YEAR - 2)]
    found = by_id(*old, *recent)
    kept, _ = agent.rank(list(found), found, THIS_YEAR)
    assert len(kept) == 6
    # Paper 8 has more citations but is 2 years old, so it isn't recent.
    assert kept[-1]["id"] == paper(7, 0)["id"]


def test_no_paper_is_added_when_the_top_5_already_have_a_recent_one(agent: ModuleType) -> None:
    found = by_id(*(paper(n, 100 + n) for n in range(1, 5)), paper(5, 200, year=THIS_YEAR), paper(6, 1, year=THIS_YEAR))
    kept, _ = agent.rank(list(found), found, THIS_YEAR)
    assert len(kept) == 5


def test_a_paper_picked_twice_counts_once_and_missing_citations_count_as_0(agent: ModuleType) -> None:
    found = by_id(paper(1, None), paper(2, 4))
    ids = ["arXiv:2401.00001", "arXiv:2401.00002", "arXiv:2401.00001"]
    kept, _ = agent.rank(ids, found, THIS_YEAR)
    assert [p["id"] for p in kept] == ["arXiv:2401.00002", "arXiv:2401.00001"]


def test_a_paper_kept_for_an_earlier_subtopic_is_skipped(agent: ModuleType) -> None:
    found = by_id(paper(1, 300), paper(2, 40), paper(3, 10))
    kept, dropped = agent.rank(list(found), found, THIS_YEAR, already_kept={"arXiv:2401.00001"})
    assert [p["id"] for p in kept] == ["arXiv:2401.00002", "arXiv:2401.00003"]
    assert dropped == []  # skipped, not made up


def test_rank_papers_keeps_each_paper_once_across_subtopics(agent: ModuleType) -> None:
    shared, other = paper(1, 300), paper(2, 40)
    events = [
        search_event("run", "search_1", [shared]),
        search_event("run", "search_2", [shared, other]),
        search_event("run", "search_3", []),
    ]
    ctx = SimpleNamespace(
        state={"plan": PLAN}, invocation_id="run", session=SimpleNamespace(events=events)
    )
    picks = {"search_1": {"ids": [shared["id"]]}, "search_2": {"ids": [shared["id"], other["id"]]}}
    text = agent.rank_papers(ctx, picks)
    numbered = [(s["n"], s["id"], s["subtopic"]) for s in ctx.state["sources"]]
    assert numbered == [
        (1, shared["id"], "Retrieval for code"),
        (2, other["id"], "Evaluating RAG"),
    ]
    assert "[1] Paper 1 (2020, 300 citations)" in text
    assert "[2] Paper 2 (2020, 40 citations)" in text
    assert ctx.state["dropped_ids"] == []


# --- The model and the Workflow -----------------------------------------------------


def test_search_agents_hand_in_their_answer_by_tool(agent: ModuleType) -> None:
    model = agent.bedrock_model("SEARCH_MODEL", answer_by_tool=True)
    assert isinstance(model, agent.AnswerByToolLiteLlm)
    assert model.capabilities.output_schema_and_tools is False


def test_the_workflow_runs_planner_then_3_searches_then_ranking(agent: ModuleType) -> None:
    edges = {(edge.from_node.name, edge.to_node.name) for edge in agent.root_agent.graph.edges}
    for n in (1, 2, 3):
        assert ("planner", f"search_{n}") in edges
        assert (f"search_{n}", "wait_for_searches") in edges
    assert ("wait_for_searches", "rank_papers") in edges


# --- The foundations agent (step 4.5) --------------------------------------------------


def call_event(run: str, author: str, tool: str, args: dict[str, Any]) -> Event:
    """A session event holding one tool call the model made."""
    call = types.FunctionCall(name=tool, args=args)
    return Event(invocation_id=run, author=author, content=types.Content(role="model", parts=[types.Part(function_call=call)]))


def foundations_guard_says(agent: ModuleType, tool_name: str, events: list[Event]) -> dict[str, str] | None:
    """Run the foundations agent's guard on one tool call, with the given session events."""
    tool_context = SimpleNamespace(
        state={"plan": PLAN}, agent_name="search_foundations", invocation_id="run", session=SimpleNamespace(events=events)
    )
    return agent.search_rules(agent.FOUNDATIONS_JOB)(SimpleNamespace(name=tool_name), {}, tool_context)


def test_the_foundations_agent_gets_the_question_and_the_main_topic(agent: ModuleType) -> None:
    ctx = SimpleNamespace(
        state={"plan": PLAN}, invocation_id="run", session=SimpleNamespace(events=[user_message("run", "How is RAG used?")])
    )
    prompt = agent.foundations_prompt(ctx)
    assert "Question: How is RAG used?" in prompt
    assert 'search_scholar_classics with the topic "retrieval augmented generation"' in prompt
    assert "max_results 15" in prompt


def test_the_foundations_guard_allows_only_the_classics_search(agent: ModuleType) -> None:
    assert foundations_guard_says(agent, "search_scholar_classics", []) is None
    refused = foundations_guard_says(agent, "search_scholar", [])
    assert refused == {"error": "Use only search_scholar_classics and set_model_response here, not search_scholar."}


def test_the_foundations_agent_may_search_5_times(agent: ModuleType) -> None:
    """3 used to block it from fetching missing classics by name (step 5.6)."""
    five = [search_event("run", "search_foundations", [], "search_scholar_classics") for _ in range(5)]
    assert foundations_guard_says(agent, "search_scholar_classics", five[:4]) is None
    refused = foundations_guard_says(agent, "search_scholar_classics", five)
    assert refused["error"].startswith("Search limit reached")


def test_the_foundations_agent_must_search_the_main_topic_before_answering(agent: ModuleType) -> None:
    refused = foundations_guard_says(agent, "set_model_response", [])
    assert refused["error"].startswith(agent.NOT_FINISHED)
    assert '"retrieval augmented generation"' in refused["error"]
    searched = [call_event("run", "search_foundations", "search_scholar_classics", {"topic": "Retrieval Augmented Generation"})]
    assert foundations_guard_says(agent, "set_model_response", searched) is None


def test_found_papers_include_the_classics_search(agent: ModuleType) -> None:
    classic = paper(7, 5000, year=2017)
    ctx = SimpleNamespace(invocation_id="run", session=SimpleNamespace(
        events=[search_event("run", "search_foundations", [classic], "search_scholar_classics")]))
    assert list(agent.found_papers(ctx, "search_foundations")) == [classic["id"]]


def test_foundational_work_gets_no_recent_paper_added(agent: ModuleType) -> None:
    old = [paper(n, 1000 + n, year=2017) for n in range(1, 7)]  # 6 old papers fill the top 5
    recent = paper(9, 5, year=THIS_YEAR)
    found = by_id(*old, recent)
    kept, _ = agent.rank(list(found), found, THIS_YEAR, add_recent=False)
    assert len(kept) == 5 and recent not in kept
    kept, _ = agent.rank(list(found), found, THIS_YEAR)
    assert kept[-1] == recent  # a subtopic still gets one recent paper added


def test_rank_papers_puts_foundational_work_first_and_keeps_it_once(agent: ModuleType) -> None:
    classic, newer = paper(1, 5000, year=2017), paper(2, 40, year=THIS_YEAR)
    events = [
        search_event("run", "search_foundations", [classic], "search_scholar_classics"),
        search_event("run", "search_1", [classic, newer]),
    ]
    ctx = SimpleNamespace(state={"plan": PLAN}, invocation_id="run", session=SimpleNamespace(events=events))
    picks = {"search_foundations": {"ids": [classic["id"]]}, "search_1": {"ids": [classic["id"], newer["id"]]}}
    text = agent.rank_papers(ctx, picks)
    numbered = [(s["n"], s["id"], s["subtopic"]) for s in ctx.state["sources"]]
    assert numbered == [(1, classic["id"], "Foundational work"), (2, newer["id"], "Retrieval for code")]
    assert text.startswith("Subtopic: Foundational work")


def test_the_workflow_runs_the_foundations_agent_beside_the_searches(agent: ModuleType) -> None:
    edges = {(edge.from_node.name, edge.to_node.name) for edge in agent.root_agent.graph.edges}
    assert ("planner", "search_foundations") in edges
    assert ("search_foundations", "wait_for_searches") in edges
