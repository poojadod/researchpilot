# ResearchPilot

**A multi-agent research assistant that writes short literature reviews and refuses to make up citations.**

Ask a research question. ResearchPilot plans the search, sends four agents to find papers at the same time, ranks what they found, and writes a 450–550 word review where every `[n]` points to a real paper it actually retrieved. Each claim is written from that paper's own abstract, and a separate citation-checker agent is built to verify every one of them.

LLMs are good at sounding like they've read the literature. They are bad at citing it: they invent papers, attach real papers to claims they never made, and miss the classics. ResearchPilot is built so that each of those failures is either impossible by design or caught by a test.

## Why it's strong

- **Made-up citations are impossible by design, not by prompting.** The writer never sees a paper id. It only sees a numbered list that Python built from real search results, and Python checks every `[n]` afterwards. Across every benchmark run: **0 made-up citations.**
- **Measured against a fair baseline, not vibes.** 30 research questions with 104 must-cite papers, run through ResearchPilot and through a single agent with the same model, tools and rules. Scored by code (do the papers exist, were the key ones found) and by an LLM judge checked against independent labels, with 95% confidence intervals.
- **CI that tests behaviour, not just code.** Every pull request runs the real pipeline on fixed questions and fails if citations break. A deliberately bad change that passed every unit test was blocked by this eval.
- **Problems found from traces, fixed with evidence.** Every run is traced in Langfuse. Reading the traces found three real failures; each fix is measured before and after (below).
- **Production plumbing, end to end.** Two MCP servers we wrote (rate limits, retries, cache), agent-to-agent calls over A2A, GitHub-to-AWS login through OIDC with no stored keys, and a deploy to Amazon Bedrock AgentCore Runtime.
- **Cheap and honest about limits.** About 2 cents and 47 seconds per review. Every limit is listed at the bottom, including what isn't finished.

## Results

30 research questions across RAG, inference, training, reasoning, agents, alignment, evaluation, safety and multimodal work, each with 3–5 must-cite papers (104 in total, every id verified). Both systems use the same model (gpt-oss-120b), the same search tool and the same writing rules. Ranges are 95% bootstrap intervals; the gap is paired by question. Run on 25 Dec 2026, checker off.

| | Single agent | ResearchPilot | Difference (95% range) |
|---|---|---|---|
| **Must-cite papers found** | 24% | **44%** | **+20 points** (+9 to +31) |
| **Citations the abstract supports** (judge) | 80% | **94.5%** | **+15 points** (+9 to +20) |
| Sentences backed by a cited paper (judge) | 80% | 95% | +15 points (+10 to +20) |
| Cited papers that exist | 100% | 100% | |
| Papers cited per review | 8.1 | 17.8 | +9.8 |
| Typical time per review | 13 s | 47 s | |
| Typical cost per review | $0.003 | $0.020 | |

- **Both quality gains are well outside chance:** neither interval comes near zero.
- **Read 94.5% as "the judge flagged 29 of 529 claims", not "94.5% correct".** The judge misses subtle overstatement (see Limits). It read all 790 claims in this run.
- **The trade-off is deliberate:** about 7× the cost and 3–4× the time of one agent, still around 2 cents a review.
- The same benchmark three days earlier gave 46% vs 25% and 94% vs 81%: the gains hold across runs.

Reproduce: `python -m benchmark.run pipeline all`, `python -m benchmark.run baseline all`, then `python -m benchmark.evaluate`. Answers and scores are in `benchmark/results/` and `benchmark/scores/`.

## How it works

```
 question
    │
    ▼
 Planner ── 3 subtopics × 2 searches, and the field's main topic
    │
    ├── Search agent 1 ─┐
    ├── Search agent 2 ─┤   all four at once, through our Semantic Scholar MCP server
    ├── Search agent 3 ─┤   (guards: own tools only, search budget, no repeated searches)
    └── Foundations ────┘   finds the field's most-cited classics
    │
    ▼
 rank_papers (Python) ── drop ids no search returned, remove repeats, keep the most cited, number them
    │
    ▼
 Writer ── cites [n] only, in each abstract's own terms  →  Python checks length, papers, every [n]
    │
    ▼
 Citation checker (Claude Agent SDK, its own A2A service) ── looks up every cited paper, judges each claim
    │
    ▼
 Reviser ── keeps, narrows, softens or removes each flagged claim  →  final review
```

The rule throughout: **the model makes judgment calls, code does exact work.** Agents decide what to search and what to write; Python does the filtering, ranking, numbering, counting and checking, because those must be right every time.

| Part | Built with |
|---|---|
| Orchestration | Google ADK 2.15 `Workflow`: parallel fan-out, join, Python steps |
| Models | gpt-oss-120b on Amazon Bedrock for the agents; DeepSeek V3.2 as judge; Claude Haiku 5.5 for the checker |
| Tools | Two MCP servers we wrote (Semantic Scholar and arXiv) with rate limits, retries and a SQLite cache |
| Agent to agent | A2A 1.0 (`a2a-sdk`) with ADK's `RemoteA2aAgent` |
| Tracing | Langfuse through OpenTelemetry (OpenInference ADK instrumentation) |
| CI | GitHub Actions: lint and unit tests on every push; the LLM-judged eval on every pull request; a manual full-benchmark job |
| Hosting | Amazon Bedrock AgentCore Runtime, deployed with the AgentCore CLI |

## Three failures found in the traces

1. **The search budget blocked the classics.** 19 of 20 empty searches were our own limit refusing the foundations agent as it looked up classic papers by name. It now gets 5 searches, and repeating a search is refused without using up the budget (repeats went from 6 to 0).
2. **The model couldn't cut to a word count.** 8 of 12 long drafts stayed over 600 words. Python now counts, and removes whole sentences to an exact length: 12 of 12 fixed.
3. **The planner sometimes answered in markdown or not at all** (10 of 30 questions). A JSON-only prompt and a retry on empty replies gave 30 of 30 plans.

## CI that blocks bad changes

On every pull request, after lint and the unit tests pass, GitHub runs the real pipeline on three questions. Semantic Scholar's answers are replayed from recordings, so a score only moves when our code does. The judge then scores each review, and the pull request fails on:

- any made-up citation or unknown `[n]`, or a missing review;
- a review far outside the length or paper-count limits;
- average judge accuracy under 85% (calibrated on repeated runs, which averaged 92–94%);
- a judge that couldn't read more than a quarter of a review's claims.

**The test:** a pull request told the writer to number papers from 0, a classic off-by-one bug. It passed all unit tests. The eval failed it: two reviews cited `[0]`, and accuracy fell to 51%.

GitHub logs in to AWS through OIDC with a role that can only call these two models. No AWS keys are stored anywhere.

## Run it

You need [uv](https://docs.astral.sh/uv/), an AWS account with Bedrock access to the models above, and optionally a [Semantic Scholar API key](https://www.semanticscholar.org/product/api).

```bash
uv sync
cp .env.example .env                                    # model ids and keys
uv run --env-file .env python scripts/check_models.py   # one tiny call per model

uv run --env-file .env adk web agents                   # web UI: pick "researchpilot" or "baseline"
```

| Task | Command |
|---|---|
| Unit tests and lint | `uv run pytest` · `uv run ruff check .` |
| Benchmark one system | `uv run --env-file .env python -m benchmark.run pipeline all` |
| Score saved answers | `uv run --env-file .env python -m benchmark.evaluate` |
| The CI eval, locally | `uv run --env-file .env python -m benchmark.ci_eval` |
| Time and cost from traces | `uv run --env-file .env python scripts/trace_dashboard.py` |
| Citation checker service | `uv run --env-file .env python -m checker.server` |
| Full benchmark on GitHub | Actions → benchmark → Run workflow |
| Deploy to AgentCore | `deploy/stage.sh && cd deploy && agentcore deploy` |

## Limits

- **The citation checker hasn't had its first real run.** It is built and tested end to end with a stand-in for Claude; Claude on Bedrock is waiting on an AWS account change. Until then reviews are marked "not checked", and all numbers here are with the checker off.
- **Abstracts only.** The writer and judge see titles and abstracts, so a claim resting on a detail inside a paper can't be verified.
- **The judge is imperfect.** It agrees with independent labels 85% of the time on calibration pairs but 76% on held-out pairs, and misses subtle overstatement. It caught 22 of 22 planted errors.
- **Coverage is the weakest number.** About half the must-cite papers are still missed, mostly because no search returns them.
- **The AgentCore deploy ran once and was removed** to avoid cost; it ran without the checker and without a Semantic Scholar key, so it was slow (141 s).

## Credits

Paper data from [Semantic Scholar](https://www.semanticscholar.org/) (Allen Institute for AI) and [arXiv](https://arxiv.org/). Thank you to arXiv for use of its open access interoperability. Semantic Scholar abstracts are never stored in this repository.

## License

[MIT](LICENSE)
