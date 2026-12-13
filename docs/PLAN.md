# ResearchPilot: build plan

ResearchPilot answers a research question with a short, cited literature review:

1. A **planner** splits the question into three sub-topics.
2. Three **search agents** run in parallel. Each calls two MCP servers we write, one for arXiv and one for Semantic Scholar.
3. A **writer** drafts a 400–600 word review that cites only papers the searches returned.
4. A **citation checker**, built on the Claude Agent SDK and running as its own A2A service, checks each claim against the abstract of the paper it cites.
5. A **reviser** fixes or removes every claim that fails.

A benchmark against a single-agent baseline then shows whether the extra agents are worth their cost.

The orchestration uses Google ADK. Every model runs on Amazon Bedrock. Tracing goes to Langfuse, the evals run in GitHub Actions, and the demo is hosted on Bedrock AgentCore.

Each choice and the reason for it is in [DECISIONS.md](DECISIONS.md).

---

## How each step works

1. **Explain:** what the step does and the ideas behind it.
2. **Decide:** the options, their trade-offs and a recommendation. You choose.
3. **Do:** only that step.
4. **Check:** run it and look at the real output.
5. **Log:** any choice goes into DECISIONS.md.

Steps marked **Decide** have a choice to make first. The options shown are proposals, not settled.

## Cost guardrails

- Every role starts on the cheapest model that might work (Claude Haiku 5.5). A role moves up only when the benchmark shows it's the weak step.
- Every model call has a `max_tokens` cap. The checker also has `max_turns` and `max_budget_usd`.
- Two AWS budgets alert on overspend: above $2 a month of real charges, and above $5 a month of usage before credits (D14).
- Nothing runs on AWS except during Phase 7, and it's torn down the same day.
- Credits before the card: models AWS sells itself are billed as AWS usage, which credits cover; Claude goes through AWS Marketplace, which may bill the card (D15).
- Free options come first: Langfuse Hobby, GitHub Actions on a public repo, IAM SigV4 instead of Cognito, Parameter Store instead of Secrets Manager.

Estimated total: about $10–12, nearly all of it model calls. Phase 5 replaces this estimate with measured costs.

---

## Phase 0 · Setup

**Goal:** every tool, account and key works before any agent code.
**Cost:** under $0.01

- [x] **0.1 Create the project with uv.** Plain app layout, no email (D1, D3, D4).
- [x] **0.2 Install Python 3.13.15 and the newest packages.** All of them import (D2, D5–D8).
- [x] **0.3 Start the decision log**, DECISIONS.md.
- [x] **0.4 Write this plan.**
- [x] **0.5 Protect secrets.** Add `.env` to `.gitignore`. Create `.env.example`, which is committed and lists the setting names, and `.env`, which isn't committed and holds the values. Comments go on their own lines, because an inline `# comment` breaks uv's parsing.
- [x] **0.6 Project basics.** Write the project description, an MIT LICENSE with your name only, and a README stub. Remove `main.py` (D9).
- [x] **0.7 Check the AWS CLI.** Profile `default`, region `us-east-1`, and identity confirmed with `aws sts get-caller-identity`.
- [ ] **0.8 Unlock Claude on Bedrock.** *You:* open an AWS Support case (Account and billing) asking to switch to pay-by-invoice for AWS Marketplace (D17). Then I accept the Haiku agreement again. Until then, Claude calls are denied (gpt-oss-120b already works). Needed by Phase 3.
  - *2026-12-12:* form submitted through the API (`put_use_case_for_model_access`), at your request.
  - Claude also needs a per-model **Marketplace agreement** (usage-based, $0.10 / $0.50 per million tokens; Sonnet would need its own).
  - Accepting it failed with `INVALID_PAYMENT_INSTRUMENT`, even though a card is on file with AutoPay.
  - **Cause:** the account is billed by AWS India (AISPL). AISPL accounts can't pay AWS Marketplace charges, including Claude, by card. AWS's troubleshooting page points to that restriction, and the alternative is pay-by-invoice, which community reports say takes up to 7 days to set up.
  - **Open:** whether your credits cover Claude, which is a Marketplace charge (D15). The test call's bill answers it about a day later.
- [ ] **0.9 Model check script.** One tiny call per role through LiteLLM, printing tokens and cost.
  - **Decided (D10):** Haiku 5.5 (`global.anthropic.claude-haiku-5-5`) for every agent and the checker, and gpt-oss-120b (`openai.gpt-oss-120b-1:0`) as the judge.
  - **Verified:** both IDs are active, and LiteLLM sends only `maxTokens`, with no `temperature`.
  - *2026-12-12:* `scripts/check_models.py` is written. The judge answers ($0.000057); Claude waits on 0.8.
- [x] **0.10 Budget alert.** Keep the two existing budgets: $2 after credits and $5 before credits (D14).
  - *2026-12-12:* the $8.98 this month came from `LlmServingStack` (Dec 8–10), which is now deleted. Old ECR images are cleaned up too.
- [x] **0.11 GitHub repo.**
  - **Decided (D12, D13):** create the repo on github.com, push with your existing Git Credential Manager login, and name the branch `main`.
  - Then a public repo `researchpilot` and the first commit.
  - *2026-12-12:* pushed as `cce6225` to https://github.com/poojadod/researchpilot.
- [x] **0.12 Keys that take time.** *You:* request a Semantic Scholar API key (it takes a few days), and create a free Langfuse project (not needed until Phase 5). *Done: both keys in `.env`. Langfuse verified (US project `researchpilot`). The S2 key is recognised (a fake key gets 403, ours gets 429), but its first calls were rate-limited; recheck at 1.5 (the Semantic Scholar client), which must retry on 429. S2 limit: 1 request per second.*

**Done when** the model check shows every role answering, and the repo is on GitHub with no secrets in it.

---

## Phase 1 · Two MCP servers

**Goal:** two small servers shared by every agent: the ADK search agents and the Claude Agent SDK checker.
**Cost:** $0, because arXiv and Semantic Scholar are free and no model is called.
This phase doesn't need Bedrock, so it can run while the form is pending.

- [x] **1.1 Learn MCP.** Clients, servers, tools and the stdio transport. Read the mcp 2.x docs for `MCPServer` (D7). *Done: covered host/client/server, the five-step flow, stdio vs streamable HTTP, and `MCPServer` in mcp 2.3. Toy demo skipped.*
- [x] **1.2 One paper shape.** *Done (D18): `servers/paper.py`.* A pydantic model shared by both servers: id, title, authors, year, venue, abstract, url.
  - **Decide:** the fields, and the id format. Proposal: canonical ids like `arXiv:2401.15884`.
- [x] **1.3 Talk to arXiv.** *Done (D19): `servers/arxiv_client.py`, `servers/rate_limit.py`.* A plain Python client first, without MCP: search, and fetch several ids in one request, sending at most one request every 3 seconds.
  - **Decide:** the `arxiv` package or httpx directly.
  - Proposal: httpx directly. The `arxiv` package uses `requests`, which is synchronous, so it blocks the server's event loop, and respx can't mock it. With httpx, both APIs share one HTTP library and one way to test.
- [x] **1.4 arXiv MCP server.** *Done (D20): `servers/arxiv_server.py`; `get_arxiv_papers` returns papers plus `not_found`.* Wrap the client as tools, such as `search_arxiv` and `get_arxiv_papers`, and log only to stderr.
- [x] **1.5 Talk to Semantic Scholar.** *Done (D21): `servers/scholar_client.py`; 4 retries with backoff; key works, 429s are Semantic Scholar being busy.* search, plus the batch endpoint for many ids at once. One request per second with the key, and exponential backoff on 429.
  - **Note:** unknown or malformed ids come back as `null`.
- [x] **1.6 Semantic Scholar MCP server** *Done: `servers/scholar_server.py`, same pattern as arXiv (D20, D21). Tested over stdio: a lookup survived three 429s. Confirmed the env trap: started without `env`, the server didn't get `S2_API_KEY`.*, such as `search_scholar` and `get_scholar_papers`.
- [x] **1.7 Cache.** *Done (D22): `servers/cache.py`, `.cache/papers.sqlite` (git-ignored), 7 days, 1 day for not found. Second demo runs: 0.16 s instead of 3.3–4.9 s.*
  - **Decide:** whether to add one. Proposal: SQLite, keyed by tool name and arguments, with a 7-day expiry. It makes evals cheap and repeatable.
- [x] **1.8 Call every tool by hand.** *Done (D23): `scripts/try_servers.py`; all 6 calls as expected.* Use a small Python client script, or MCP Inspector, which needs Node (`brew install node`).
- [x] **1.9 Offline tests with mocked HTTP:** *Done (D24): 78 tests in `tests/`, 1.3 s, pass with the network blocked.* parsing, id normalisation, missing papers, and a retried 429.

**Done when** every tool works when called by hand, and `uv run pytest` passes with the network off.

**Known traps:**
- arXiv's search ranks well-known papers poorly.
- arXiv leaves unknown ids out of its response.
- The Semantic Scholar shared pool returns 429 often, so expect it without a key.

---

## Phase 2 · The ADK pipeline: planner, parallel search, writer

**Goal:** a question goes in and a cited draft comes out, with every step visible in `adk web`.
**Cost:** about $1

- [ ] **2.1 Learn ADK.** `LlmAgent` vs workflow agents, session state, and `output_key`.
- [ ] **2.2 First agent.** One `LlmAgent` through LiteLLM that answers in `adk web`. This proves the Bedrock connection.
  - **Decide:** the agents' model. Haiku 5.5 if Claude is unlocked and credits cover it; otherwise gpt-oss-120b, paid by credits (D15, D17).
- [ ] **2.3 Connect the MCP servers** with `McpToolset`:
  - One shared toolset per server, so the rate limits hold.
  - Raise the stdio timeout from 5 s to about 60 s.
  - Pass `S2_API_KEY` to the server explicitly, because stdio servers start with almost no environment variables.
- [ ] **2.4 Measure tool-result tokens.** ADK used to send both the text result and the structured result to the model, about 2× the tokens.
  - **Decide:** whether to turn structured output off, after measuring on mcp 2.x.
- [ ] **2.5 Planner.** *You* write the prompt: exactly three sub-topics with two search queries each, as JSON, saved to state.
- [ ] **2.6 Search agents.** *You* write the prompt: agent *i* owns sub-topic *i* and copies ids only from tool results. Three of them run inside a `ParallelAgent`.
- [ ] **2.7 Writer.** *You* write the prompt: 400–600 words with [n] markers, citing only ids found in state, and returning the draft and its sources as JSON.
- [ ] **2.8 Run three questions in `adk web`.** Read every agent's input and output, and note the token counts.

**Done when** a test question gets a 400–600 word review citing at least 8 different papers, every id taken from a tool result.

---

## Phase 3 · The citation checker: Claude Agent SDK behind A2A

**Goal:** a separate service that trusts nothing the writer says. It looks up every cited paper itself and judges each claim against the real abstract.
**Cost:** about $1

- [ ] **3.1 Check that ADK works with a2a-sdk 1.x** (D6). Run a tiny ADK agent as an A2A server with `to_a2a`, and call it from `RemoteA2aAgent`. If they don't work together, decide how to fix that before building the checker.
- [ ] **3.2 Learn the Claude Agent SDK and A2A.** Agent cards, messages and tasks. MCP connects an agent to tools; A2A connects one agent to another.
- [ ] **3.3 Build the checker** with `ClaudeAgentOptions`:
  - Only our two batch-lookup tools (`mcp_servers`, `allowed_tools`), with every built-in tool off.
  - `model` always set from `CHECKER_MODEL`, because the SDK's Bedrock default is Opus, the most expensive model.
  - `max_turns` and `max_budget_usd` caps.
  - `CLAUDE_CODE_USE_BEDROCK=1` so it calls Bedrock.
- [ ] **3.4 Verdicts as structured output** (`output_format` with a JSON schema): supported, partial, unsupported, or not_found. *You* write the rubric.
- [ ] **3.5 A2A server on port 9000** with an agent card that advertises one skill, `verify_citations`, built on a2a-sdk 1.x.
- [ ] **3.6 Test by hand with curl:** fetch the agent card, then send one sample draft.
- [ ] **3.7 Add the checker to the pipeline** as a `RemoteA2aAgent` right after the writer.
- [ ] **3.8 Reviser.** *You* write the prompt: keep supported claims, soften partial ones, and remove unsupported and not_found ones along with their references.
- [ ] **3.9 Plant a wrong citation** and confirm the checker flags it and the reviser removes it.

**Done when** the planted citation is marked unsupported and is gone from the final review.

---

## Phase 4 · Benchmark against a single-agent baseline

**Goal:** numbers you can defend. The same questions go through both systems. Checks that need no model score them, and so does a judge whose agreement with your own labels has been measured.
**Cost:** $3–5

- [ ] **4.1 Baseline:** one `LlmAgent` with the same model and the same tools, and no planner, parallel search or checker.
- [ ] **4.2 Questions.** *You* write about 30, each with 3–5 papers it must cite, every id confirmed with the arXiv tool.
  - **Decide:** the topics and the number of questions.
- [ ] **4.3 Checks that need no model:**
  - Citation validity: the share of cited ids that resolve to a real paper.
  - Source coverage: the share of must-cite papers the review cites.
- [ ] **4.4 LLM judge** for citation accuracy and faithfulness. *You* write the rubric.
  - **Decide:** the judge model. Proposal: gpt-oss-120b at temperature 0. It comes from a different model family from the agents, so it can't favour Claude's writing.
- [ ] **4.5 Calibrate the judge.** *You* label about 50 claim and abstract pairs. Measure agreement and Cohen's kappa, and tighten the rubric until agreement is at least 80%.
- [ ] **4.6 Run both systems** with pinned model IDs. Save the raw outputs, and report each metric's mean with a bootstrap 95% interval.
- [ ] **4.7 Upgrade decision.** Find the weakest step from the scores. If it's the writer, rerun with only the writer on Sonnet 5.5, and keep it only if the gain is larger than the interval.

**Done when** one table compares both systems on every metric, plus latency and cost, and says how often the judge agreed with your labels.

---

## Phase 5 · Tracing with OpenTelemetry and Langfuse

**Goal:** one trace per question that shows where the time and money went. These measured costs replace the estimates in this plan.
**Cost:** $0, on the Langfuse Hobby plan (50,000 events a month).

- [ ] **5.1 Learn** traces, spans and attributes, and how `traceparent` carries a trace across services.
- [ ] **5.2 Start tracing once**, before any agent is created, with Langfuse and the ADK instrumentation.
- [ ] **5.3 One trace per question**, tagged multi or baseline, with the question id, git commit and model IDs.
- [ ] **5.4 Checker spans** with the tokens and cost from the SDK's result message, through the Claude Agent SDK instrumentation.
- [ ] **5.5 Carry `traceparent` across the A2A call**, so the checker's spans appear inside the orchestrator's trace.
- [ ] **5.6 Find and fix three real failures** in the traces, such as a repeated query, a burst of 429s, or a cited paper that no search returned. Note each one for the README.
- [ ] **5.7 Dashboard:** latency p50 and p95, and cost per task, split by tag.

**Done when** one question shows a single trace tree: planner, three parallel searches with their tool calls, writer, checker, reviser. Every model call shows tokens and cost.

---

## Phase 6 · Evals in CI

**Goal:** a change that hurts citations fails its pull request before it merges.
**Cost:** about $2

- [ ] **6.1 Job on every push:** ruff and the offline tests. It needs no keys.
- [ ] **6.2 Record tool responses** for a few fixed questions.
  - arXiv metadata is CC0, so it's kept in full.
  - Semantic Scholar responses keep only ids, titles, years and counts. Its abstracts must not go in the public repo.
- [ ] **6.3 Pull-request job:** run the fixed questions against the recordings. It fails if citation validity is under 100%, or if accuracy drops more than a set margin below the saved baseline.
- [ ] **6.4 Manual job:** the full benchmark, with results saved as a workflow artifact.
- [ ] **6.5 GitHub to AWS through OIDC.** A role that may invoke only our models, with no stored AWS keys. *You* create it in the console from a step list.
- [ ] **6.6 A deliberately bad pull request** that weakens the writer's citation rule. Watch CI fail it.

**Done when** the bad pull request fails the eval.

---

## Phase 7 · Deploy on Bedrock AgentCore Runtime

**Goal:** the same two services on AWS: the orchestrator as one runtime, and the checker as a second runtime that only the orchestrator can call. Deploy only after everything works locally, and tear down the same day.
**Cost:** under $2

- [ ] **7.1 Install the AgentCore CLI.** It needs Node.
  - **Decide:** check the current install method first, because the tooling changes quickly.
- [ ] **7.2 Orchestrator runtime** (HTTP protocol). The two MCP servers run inside it over stdio.
- [ ] **7.3 Checker runtime** (A2A protocol). It reaches Bedrock with its IAM role, so it needs no model key.
- [ ] **7.4 SigV4 between them.** The checker's policy admits only the orchestrator's role. *You* write the policy.
- [ ] **7.5 Secrets in SSM Parameter Store** (free) for the Semantic Scholar and Langfuse keys.
- [ ] **7.6 Traces to Langfuse**, and CloudWatch logs that expire after 7 days.
- [ ] **7.7 Deploy, then send a test question.** Find the A2A hop in its trace, and check `requireMMDSV2` in the runtime status.
- [ ] **7.8 Tear down** both runtimes and their container images. Confirm in the console that nothing is left.

**Done when** the deployed system answers with a checked review, one trace covers both runtimes, and both runtimes are gone afterwards.

---

## Phase 8 · Ship it

**Goal:** a repo someone can skim in a minute and rerun from the README.
**Cost:** $0

- [ ] **8.1 README:**
  - The problem, an architecture diagram and how to run it.
  - The results table, the three failures found in Phase 5, and cost per task.
  - Known limits, and credits to Semantic Scholar and arXiv as their terms require.
- [ ] **8.2 Record a 60–90 second demo:** one question in `adk web`, then its trace in Langfuse.
- [ ] **8.3 Check the final AWS bill.** Confirm what the credits covered, and that nothing is still running.
- [ ] **8.4 Tag v1.0.**

**Done when** someone can clone the repo, follow the README and reproduce the results table.
