# ResearchPilot

A multi-agent research assistant. Ask a research question and get a short literature review in which every citation has been checked against the paper it cites.

> **Work in progress.** The build plan is in [docs/PLAN.md](docs/PLAN.md), and the reason behind each choice is in [docs/DECISIONS.md](docs/DECISIONS.md).

## Setup

You need [uv](https://docs.astral.sh/uv/) and an AWS account with Amazon Bedrock access.

```bash
uv sync
cp .env.example .env
# Fill in .env, then check that every model answers:
uv run --env-file .env python scripts/check_models.py
```

## License

[MIT](LICENSE)
