"""Step 5.2: tell Langfuse what our Bedrock models cost, so traces show dollars, not only tokens.

Run from the project root:
    uv run --env-file .env python scripts/langfuse_prices.py

Langfuse prices the models it knows; gpt-oss on Bedrock isn't one of them, so every
trace showed $0. This adds one price per model id in .env (PLANNER_MODEL, SEARCH_MODEL and
the rest), taken from LiteLLM's price list, the same one benchmark/run.py uses. A model
Langfuse already has a price for is skipped, so running it again changes nothing.

Your project's API keys need permission to change model prices ("models:CUD"); without
it, the script prints the same price for you to add on the Langfuse website instead.

Cost: $0 (it only changes a setting in your Langfuse project).
"""

import os
import re

import litellm
from langfuse import get_client
from langfuse.api.commons.errors.access_denied_error import AccessDeniedError

ROLES = ("PLANNER_MODEL", "SEARCH_MODEL", "WRITER_MODEL", "REVISER_MODEL", "BASELINE_MODEL")


def price_per_token(model: str) -> tuple[float, float] | None:
    """LiteLLM's dollars per input token and per output token for this Bedrock model, or None if unknown."""
    try:
        return litellm.cost_per_token(model=f"bedrock/{model}", prompt_tokens=1, completion_tokens=1)
    except Exception:  # noqa: BLE001 - an unknown model is reported, not fatal
        return None


def main() -> None:
    api = get_client().api
    priced = {m.model_name for m in api.models.list().data}
    for model in sorted({os.environ[r] for r in ROLES if os.environ.get(r)}):
        if model in priced:
            print(f"{model}: already priced")
            continue
        price = price_per_token(model)
        if price is None:
            print(f"{model}: LiteLLM has no price for it; skipped")
            continue
        pattern = f"(?i)^{re.escape(model)}$"  # the exact id, as Langfuse sees it on each generation
        try:
            api.models.create(model_name=model, match_pattern=pattern, unit="TOKENS", input_price=price[0], output_price=price[1])
        except AccessDeniedError:
            print(f"{model}: these API keys may not change model prices. Add it on the Langfuse website instead:\n"
                  f"  Project settings > Models > Add model definition\n"
                  f"  Model name: {model}\n  Match pattern: {pattern}\n  Unit: tokens\n"
                  f"  Input price per token: {price[0]:.10f}\n  Output price per token: {price[1]:.10f}")
            continue
        print(f"{model}: added, ${price[0] * 1e6:.2f} / ${price[1] * 1e6:.2f} per million tokens in / out")


if __name__ == "__main__":
    main()
