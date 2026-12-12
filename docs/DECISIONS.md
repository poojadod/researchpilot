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
