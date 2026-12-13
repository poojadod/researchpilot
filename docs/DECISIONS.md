# Decisions

One entry per choice that shapes the project. Each entry says what we picked, why, and what we turned down.
New entries go at the bottom. If a decision changes, add a new entry that replaces the old one; don't edit history.

---

## D1. uv manages Python, packages and the virtual environment

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** Use [uv](https://docs.astral.sh/uv/) for everything: installing Python, creating `.venv`, adding packages and locking versions.

**Why:**
- One tool replaces pip, venv, pip-tools and pyenv.
- `uv.lock` records the exact version of all 123 installed packages, so CI and AWS install exactly what runs on this Mac.
- It's fast: a full install takes seconds, which matters when CI reinstalls on every push.

**Turned down:**
- pip + venv: no lockfile, so two installs a month apart can differ.
- Poetry: slower, and it doesn't install Python itself.
- Conda: heavy, and built for data-science binaries we don't need.

---

## D2. Python 3.13, installed by uv (3.13.15)

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** `requires-python = ">=3.13"`, with `.python-version` pinned to `3.13`. uv installs its own Python 3.13.15 instead of reusing Homebrew's.

**Why:**
- 3.13 is the newest version that every package supports and is tested on. claude-agent-sdk and bedrock-agentcore are tested only up to 3.13.
- AgentCore Runtime supports Python 3.10 to 3.14 and recommends 3.13, so local and deployed code run the same version.
- Homebrew's Python was 3.13.1, 14 bug-fix releases behind. A `brew upgrade` can also replace it and break `.venv`. uv's copy changes only when we ask it to.

**Turned down:**
- 3.14: some packages aren't tested on it yet.
- 3.12: older, and nothing needed it.

---

## D3. Plain app layout (`uv init --no-package`)

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** The project is an app, not an installable library. There's no `src/` folder and no build system; top-level folders hold the code.

**Why:**
- We never publish this to PyPI, so a build system only adds ceremony.
- `adk web` finds agents by folder, which suits a plain layout.

**Turned down:** uv 0.12's default (`--app`), which now creates a `src/` package with a build system and a console script.

**Consequence:** the project isn't installed into `.venv`. We run code with `uv run python -m <module>` from the project root, and pytest needs `pythonpath = ["."]` in its config (added when we write the first test).

---

## D4. No author email in `pyproject.toml`

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** Create the project with `--author-from none`.

**Why:** the repo will be public, and bots collect email addresses from public repos. The name goes in the LICENSE instead.

---

## D5. The newest release of every package, locked in `uv.lock`

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** Install the newest release of every package. `pyproject.toml` sets minimums (`>=`); `uv.lock` pins the exact versions. Upgrades happen only on purpose, with `uv lock --upgrade`, followed by a test run.

**Why:**
- A new project should start on current APIs rather than migrate later.
- The lock makes every install repeatable, even though the minimums allow newer versions.
- The LiteLLM minimum (1.112.0) sits far above the two compromised releases, 1.82.7 and 1.82.8.

**Installed (2026-12-02):** google-adk 2.15.1, litellm 1.112.0, claude-agent-sdk 0.2.189, boto3 1.44.18, mcp 2.3.0, arxiv 4.1.0, httpx 0.29.0, pydantic 2.14.4, a2a-sdk 1.4.0, uvicorn 0.55.0, langfuse 5.3.0, openinference-instrumentation-google-adk 1.1.9, openinference-instrumentation-claude-agent-sdk 0.1.32, bedrock-agentcore 1.30.0. Dev only: pytest 9.2.0, pytest-asyncio 1.5.0, respx 0.23.1, ruff 0.17.6.

**Consequence:** code samples written for older versions don't apply. See D6 and D7.

---

## D6. `bedrock-agentcore[a2a-v1]`, so a2a-sdk is 1.x

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** Install AgentCore's `a2a-v1` extra, not its `a2a` extra.

**Why:** the `a2a` extra caps a2a-sdk below 0.4, the old protocol version. `a2a-v1` allows a2a-sdk 1.x, and google-adk's `a2a` extra accepts that too. So all three agree on a2a-sdk 1.4.0.

**Consequence:** a2a-sdk 1.x moved its server code. There's no `a2a.server.apps` module any more; servers are built from `a2a.server.routes`. ADK's `RemoteA2aAgent` and `to_a2a` import cleanly, but we haven't run them against a 1.x server yet. That check is the first step of Phase 3.

---

## D7. MCP Python SDK 2.x: `MCPServer`, not `FastMCP`

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** Write both MCP servers against mcp 2.x.

**Why:** it's the current major version (D5).

**Consequence:** `FastMCP` was renamed: `from mcp.server.mcpserver import MCPServer`. Importing `mcp.server.fastmcp` now raises an error that points to the [migration guide](https://py.sdk.modelcontextprotocol.io/v2/migration/). Tutorials and older drafts written for v1 need translating.

---

## D8. Test and lint tools live in a `dev` group

**Date:** 2026-12-02 · **Cost:** $0

**Decision:** pytest, pytest-asyncio, respx and ruff go in `[dependency-groups] dev`, not in the main dependencies.

**Why:** they're needed on this Mac and in CI, but not in the deployed container. Leaving them out keeps the AgentCore image smaller.

---

## D9. MIT License, with the name only

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** An MIT `LICENSE` with "Copyright (c) 2026 Pooja Doddannavar", the name from `git config user.name`.

**Why:**
- MIT is the shortest common license and the one recruiters and reviewers recognise at a glance. Anyone may reuse the code if they keep the notice.
- The name alone gives credit without publishing an email address (D4).

**Turned down:** Apache-2.0. It adds a patent grant, which matters for companies shipping products, not for a portfolio project, and it's four times longer.

---

## D10. Claude Haiku 5.5 for every agent, gpt-oss-120b as the judge

**Date:** 2026-12-12 · **Cost:** $0 to decide

**Decision:** Each role's Bedrock model ID lives in `.env`:

| Role | Model ID |
|---|---|
| planner, search, writer, reviser, checker | `global.anthropic.claude-haiku-5-5` |
| judge | `openai.gpt-oss-120b-1:0` |

The IDs are stored bare. Code adds the `bedrock/` prefix that LiteLLM needs; the Claude Agent SDK takes the ID as it is.

**Why:**
- Haiku 5.5 is the cheapest current Claude model. A role moves up to Sonnet 5.5 only if the Phase 4 benchmark shows that role is the weak step.
- The `global.` profile sends each request to any region with spare capacity. LiteLLM's price table lists it at $0.10 / $0.50 per million input / output tokens, against $0.11 / $0.55 for the `us.` profile.
- The judge comes from a different model family, so it can't favour Claude's writing. It costs $0.15 / $0.60.

**Checked (2026-12-12):**
- Both IDs are listed as ACTIVE in us-east-1.
- LiteLLM 1.112.0 builds the Haiku request with only `maxTokens` in `inferenceConfig`: no `temperature`, `top_p` or `top_k`, which Haiku 5.5 would reject.

**Turned down:** the `us.` profiles, which cost 10% more for no benefit here.

---

## D11. The GitHub CLI (`gh`), installed with Homebrew

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** Install `gh` (2.106.1) and use it to create the repo.

**Why:** Phase 6 needs repo secrets, workflow runs and pull requests. With `gh` each of those is one command we can script and repeat, instead of clicking through the website.

**Turned down:** creating the repo on github.com. It's fine once, but every later GitHub step would also be manual.

---

## D12. The default branch is `main`

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** Rename the unborn `master` branch to `main` before the first commit.

**Why:** GitHub names new repos' default branch `main`, so the local and remote names match and nothing needs renaming after the first push.

---

## D13. Push with your existing Git Credential Manager login; create the repo on github.com (replaces D11)

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** Don't log in to `gh`. Create the empty repo on github.com, and push over HTTPS with Git Credential Manager, which this Mac already uses for your other GitHub repos.

**Why:**
- The connection already exists and works, so there's no new token to create, store or revoke.
- `gh` would only have saved one click here: creating the repo.

**Consequence:** in Phase 6, repo secrets are added on the website (Settings → Secrets and variables → Actions). `gh` stays installed but logged out, so it has no access to your account. `brew uninstall gh` removes it.

---

## D14. Keep the two existing AWS budgets instead of adding a $10 one

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** No new budget. The account already has two monthly budgets, and together they cover what the $10 alert was for:

| Budget | Counts | Alerts |
|---|---|---|
| `info7375-midterm-2usd` | spend after credits, so money you actually pay | above $2 |
| `monthly-cost-alarm-5usd` | spend before credits, so how fast credits are used | at 50% and 100% of $5, and when the forecast passes $5 |

**Why:**
- The $2 budget fires the moment real money is charged, which is the main risk.
- The $5 budget has already proved useful. In December it flagged `LlmServingStack`, which ran for about 27 hours (Dec 8–10) and used $8.89 of credits.
- A third budget would need another email address, and AWS's free allowance has been the first two budgets.

**Also done (2026-12-12):** deleted the `rag-qa` ECR repository, and every image in CDK's asset repository. The empty CDK repository was kept, so `cdk deploy` still works. Nothing on the account now runs or costs more than about half a cent a month.

---

## D15. No LLM gateway; pay with AWS credits, not the card

**Date:** 2026-12-12 · **Cost:** $0

**Decision:**
- Keep LiteLLM as a library inside our code.
- Spend should come from AWS credits. Card charges should be rare and small.

**Why:**
- The library already gives one interface for every model, model switching through `.env`, and cost per call.
- A gateway (LiteLLM Proxy, OpenRouter, Portkey) adds a server to run. Phase 7 would then need a third deployed container.
- A gateway changes how calls reach the models, not who sells them, so it doesn't decide what credits cover.
- Hosted gateways bill a card, which goes against the credits rule.

**What the credits rule means for models:**
- **Billed as AWS usage, so credits apply:** gpt-oss-120b and Amazon Nova. AWS says "Agreement not supported" for them, so AWS sells them itself.
- **Possibly charged to the card:** Claude. Anthropic sells it through AWS Marketplace, and many promotional credits don't cover Marketplace charges.
- **Needed either way:** the Claude agreement, because the checker (Claude Agent SDK) runs only Claude models.
- **If credits don't cover Claude:** the agents and the judge move to models AWS sells, and only the checker stays on Claude. That replaces D10.

**Turned down:** LiteLLM Proxy for now. It's worth reconsidering in Phase 5 if hard per-agent spending limits or automatic fallbacks become necessary.

---

## D16. Add a card so the checker can use Claude

**Date:** 2026-12-12 · **Cost:** estimated under $1 on the card for the whole project

**Decision:** Add a card to the AWS account so Anthropic's Marketplace agreement can go through. The citation checker keeps the Claude Agent SDK on Claude Haiku 5.5.

**Why:**
- AWS Marketplace refused the agreement without a valid card (`INVALID_PAYMENT_INSTRUMENT`), even with credits on the account.
- The Claude Agent SDK runs only Claude models, and it's a core part of the project.
- The checker reads one draft and a few abstracts per question, so its share of the spend is small.
- The $2 budget, which counts real charges, emails if card charges pass $2.

**Still open:** which model the other agents use. That depends on whether the credits cover Claude, which the test call's bill shows about a day later:
- **Credits cover Claude:** every agent stays on Haiku (D10).
- **They don't:** the planner, searchers, writer and reviser move to gpt-oss-120b, paid by credits, and the judge goes to a third model family so it doesn't grade its own family's writing.

**Turned down:** dropping Claude and rebuilding the checker on Strands Agents or ADK. That would cost $0 on the card, but the project would lose the Claude Agent SDK.

---

## D17. Claude through pay-by-invoice, set up later (replaces D16)

**Date:** 2026-12-12 · **Cost:** $0 for now

**Decision:** Unlock Claude by asking AWS Support to switch the account to pay-by-invoice for AWS Marketplace. You'll open the case when it suits you. Until then, nothing in the project uses Claude.

**Why D16 didn't work:**
- A Mastercard with AutoPay was already on file.
- The account is billed by AWS India (AISPL), and AWS India accounts can't pay Marketplace charges, which include Claude, by card. Users report UPI fails too.
- Invoicing is the route AWS points to.

**Consequence:**
- Phases 1 and 2 don't need Claude: the MCP servers use no model, and the ADK agents can run on models AWS sells itself.
- Phase 3 (the checker) is where Claude matters. If invoicing isn't approved by then, we choose between Anthropic's own API (about $5 prepaid on a card) and a checker built with Strands Agents or ADK on Nova or gpt-oss, paid by credits.
- The use-case form is submitted. The Haiku agreement gets accepted again once invoicing is active.

---

## D18. One `Paper` model, with ids in Semantic Scholar's format

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** Both MCP servers return the same pydantic model, `Paper` in `servers/paper.py`. Its id is the first of these the paper has: `arXiv:2401.15884` (version removed), `DOI:10.x/...` (lower-cased), `CorpusId:123`.

**Why:**
- Semantic Scholar's API accepts these ids as they are, including in the batch endpoint, so the checker never converts ids.
- The same paper found by both servers gets the same id, so duplicates are easy to remove.
- Pydantic converts types, catches bad data where it enters, and turns a paper into JSON in one call. MCP, ADK and the Claude Agent SDK all use it.

**Fields:** the plan's seven (id, title, authors, year, venue, abstract, url), plus `source` (which server found it) and `citation_count` (Semantic Scholar only, to work around arXiv ranking famous papers poorly). Missing values are `None`, never `""`, so the checker can say "no abstract, can't verify".

**Turned down:** Semantic Scholar's 40-character hash ids (unreadable, and the arXiv server can't produce them without an extra call), and URLs as ids (several forms for one paper).

---

## D19. arXiv through httpx, not the `arxiv` package

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** `servers/arxiv_client.py` calls arXiv's API with httpx and parses its Atom XML with Python's built-in `xml.etree`. The `arxiv` package (and `lxml`, which came with it) is removed.

**Why:**
- `arxiv` 4.1.0 is built on `requests`, has no async support and waits with `time.sleep`, which would freeze the async MCP server during arXiv's 3-second gaps.
- Semantic Scholar has no official client, so it uses httpx anyway: one HTTP library, and one way to fake HTTP in tests (respx).
- Parsing the XML ourselves is about 30 lines.

**What testing arXiv showed (4 requests):**
- Plain words are joined with OR: 1.2 million matches for a 4-word query. `build_query()` joins them with AND (4,305 matches); "quoted phrases" stay whole; queries already in arXiv syntax are sent unchanged.
- Unknown ids are silently left out; one malformed id makes the whole batch fail with HTTP 400, so `get_papers()` drops malformed ids first.
- A batch returns at most 10 papers unless `max_results` is set.

**Also added:** `servers/rate_limit.py`, an async rate limiter that the Semantic Scholar client will reuse (1 request per second).

---

## D20. Lookups report missing ids in a `not_found` list

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** `get_arxiv_papers` returns a `PaperLookup`: the papers found, in the order asked, plus `not_found`, the ids (as given) that match no paper or aren't valid. `PaperLookup` lives in `servers/paper.py`, so the Semantic Scholar lookup returns the same shape.

**Why:** a made-up citation is exactly what the checker must catch. arXiv silently leaves unknown ids out; with only the papers returned, the LLM would have to compare lists itself, which LLMs do unreliably.

**Turned down:** returning only the papers found.

**Also in step 1.4 (`servers/arxiv_server.py`):**
- One `ArxivClient` for the whole server, created in a lifespan, so every tool call shares one rate limiter.
- Expected failures (empty query, arXiv errors, no connection) are raised as `ToolError`, whose message reaches the LLM. mcp 2.3 hides the message of any other exception from the client and logs the traceback to stderr.
- Both tools are marked read-only and open-world (`ToolAnnotations`). Parameter descriptions use `Annotated[..., Field(description=...)]`, so the LLM sees them in the input schema.
- Checked with a stdio client: the handshake, both tools listed with input and output schemas, `ctx` hidden from the inputs, `not_found: ['2401.99999', 'not-an-id']`, and requests 3 seconds apart.

---

## D21. Semantic Scholar: retry 429s with exponential backoff

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** `servers/scholar_client.py` retries 429 and server errors (500, 502, 503, 504) up to 4 times, waiting 1, 2, 4, then 8 seconds plus up to 0.5 s of random jitter, or what a `Retry-After` header asks for (capped at 30 s). Every try waits its turn with the rate limiter (1 request per second). After the last try it raises, and the MCP server (step 1.6) turns that into a `ToolError`.

**Why:** Semantic Scholar answers 429 often. Failing at once would hand agents frequent errors.

**Turned down:** failing at once and letting the agent decide.

**What testing showed (2026-12-12):**
- The key works, but 429s come and go with and without it, even 4 seconds apart, so Semantic Scholar is busy for everyone. One run got 429 on all 5 tries over 16 seconds; the next run needed no retries. No `Retry-After` header was sent.
- The batch endpoint answers `null` for unknown or junk ids instead of failing the whole batch (unlike arXiv), in the same order as the ids sent.
- The same paper asked for by arXiv id and by CorpusId comes back twice; the client keeps it once.
- Hyphens make no difference to search (87,286 results both ways). Preprints have the venue "arXiv.org".
- A DOI link for Ragas resolved to `arXiv:2309.15217`, the same id the arXiv server gives it.

**Watch:** if 429s still exhaust the retries in later phases, lengthen the waits (for example 2, 4, 8, 16 s); the cache (step 1.7) also cuts repeated calls.

---

## D22. A SQLite paper cache, 7 days (1 day for "not found")

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** `servers/cache.py` keeps search results and single-paper lookups in `.cache/papers.sqlite` (Python's built-in `sqlite3`, nothing to install). Searches are keyed by source, result count and query; lookups by source and id, so a batch only fetches the ids the cache doesn't know. Papers and searches expire after 7 days, "not found" after 1 day. Both clients take an optional `cache`; both servers open it in their lifespan. `.cache/` is git-ignored.

**Why:**
- Fewer calls to Semantic Scholar, which answers 429 often.
- Repeatable benchmarks: both systems in Phase 4 see the same results.
- Speed: a second run of each demo took 0.16 s instead of 3.3–4.9 s, with no requests.

**Details:**
- WAL mode and a 5-second lock timeout, because both servers share the file.
- Expiry uses the wall clock (`time.time`), since it must survive restarts; expired rows are ignored, then deleted when the cache is next opened.
- SQLite calls block, but a local read takes well under a millisecond.
- The cache holds Semantic Scholar abstracts, which must not be published; hence `.cache/` in `.gitignore`.

**Turned down:** no cache (slower, more 429s, results drift between runs), and a memory-only cache (lost each time an agent starts a fresh server).

**Watch:** arXiv sometimes returns empty results by mistake; a real paper cached as "not found" would be hidden for up to a day.

---

## D23. Hand-check the tools with a script in the repo

**Date:** 2026-12-12 · **Cost:** $0

**Decision:** `scripts/try_servers.py` starts both MCP servers over stdio the way an agent does (passing `S2_API_KEY` explicitly), lists their tools as the LLM sees them, calls all 4 tools with real arguments, checks each answer (error or not, and the expected `not_found` ids), and prints the servers' own log lines. Exit code 0 means all 6 calls behaved as expected. Run: `uv run --env-file .env python scripts/try_servers.py`.

**Why:** repeatable after any change with one command, and it documents how to start the servers correctly.

**Turned down:** MCP Inspector as the main check (point and click, not repeatable, nothing saved). It's still fine for exploring by hand: `npx @modelcontextprotocol/inspector`.

---

## D24. Offline tests: a real arXiv reply, hand-written Semantic Scholar data

**Date:** 2026-12-13 · **Cost:** $0

**Decision:** 78 tests in `tests/`, run with `uv run pytest` (about 1.3 s). respx fakes every HTTP reply and fails a test that tries anything else. arXiv test data is real replies saved in `tests/fixtures/` (arXiv metadata is CC0). Semantic Scholar test data is small hand-written JSON with made-up abstracts, because its real abstracts must not be published. The servers are tested through the real MCP protocol with mcp's in-memory `Client`, each with a temporary cache.

**Why:** fast, repeatable, no 429s, and ready for CI (Phase 6).

**Details:**
- `tests/conftest.py` sets every rate-limit gap and retry wait to 0, so retry tests don't sleep.
- pytest settings in `pyproject.toml`: `pythonpath = ["."]` (D3), `asyncio_mode = "auto"`.
- Proof of "network off": with every request forced through a dead proxy (`ConnectError` confirmed), all 78 still pass.
- ruff's findings fixed: `typing.Self` for `__aenter__`/`__enter__`, one combined `async with`, `itertools.pairwise`, sorted imports, and a deliberate catch-all in `check_models.py` marked `noqa`.

**Turned down:** saving real Semantic Scholar replies (abstracts would be published).
