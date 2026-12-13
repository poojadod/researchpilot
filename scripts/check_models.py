"""Step 0.9: prove every role's model answers on Bedrock, and show what it costs.

Run from the project root:
    uv run --env-file .env python scripts/check_models.py

Each distinct model gets one tiny call through LiteLLM (roles that share a model
share the call). For each one it prints the tokens, the cost, and any sampling
settings LiteLLM put in the request. Claude Haiku 5.5 rejects non-default
temperature, top_p and top_k, so for Claude that column must say "none".

Cost: well under $0.01 for the whole run.
"""

import json
import logging
import os
import sys
import time

import litellm
from litellm.integrations.custom_logger import CustomLogger

ROLES = [
    "PLANNER_MODEL",
    "SEARCH_MODEL",
    "WRITER_MODEL",
    "REVISER_MODEL",
    "CHECKER_MODEL",
    "JUDGE_MODEL",
]
PROMPT = "Reply with exactly one word: ready"
# Room for a short reasoning pass: gpt-oss reasons before it answers, and reasoning
# tokens count against this cap. 256 output tokens cost at most $0.00015.
MAX_TOKENS = 256
SAMPLING_KEYS = ("temperature", "topP", "top_p", "topK", "top_k")


class RequestRecorder(CustomLogger):
    """Keeps the last request body LiteLLM built, just before it is sent."""

    def __init__(self) -> None:
        super().__init__()
        self.body: dict = {}

    def log_pre_api_call(self, model, messages, kwargs):
        body = (kwargs.get("additional_args") or {}).get("complete_input_dict") or {}
        # For Bedrock the body is already the signed JSON string, so parse it back.
        self.body = json.loads(body) if isinstance(body, str) else body


def sampling_sent(body: dict) -> str:
    """The sampling settings in a Bedrock Converse request body, or 'none'."""
    if not body:
        return "unknown (request body not captured)"
    found = {}
    for section in (body, body.get("inferenceConfig") or {}, body.get("additionalModelRequestFields") or {}):
        for key in SAMPLING_KEYS:
            if key in section:
                found[key] = section[key]
    return ", ".join(f"{k}={v}" for k, v in found.items()) or "none"


def main() -> int:
    missing = [role for role in ROLES if not os.environ.get(role)]
    if missing:
        print(f"Missing in .env: {', '.join(missing)}. Did you run with --env-file .env?")
        return 1

    roles_by_model: dict[str, list[str]] = {}
    for role in ROLES:
        model_id = os.environ[role]
        roles_by_model.setdefault(model_id, []).append(role.removesuffix("_MODEL").lower())

    # Our own FAILED line says what went wrong; LiteLLM's banner and traceback only add noise.
    litellm.suppress_debug_info = True
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)

    recorder = RequestRecorder()
    litellm.callbacks = [recorder]
    region = os.environ.get("AWS_REGION", "(unset)")
    print(f"AWS profile {os.environ.get('AWS_PROFILE', '(default chain)')}, region {region}\n")

    failures = 0
    total_cost = 0.0
    for model_id, roles in roles_by_model.items():
        print(f"{model_id}  [{', '.join(roles)}]")
        recorder.body = {}
        start = time.perf_counter()
        try:
            response = litellm.completion(
                model=f"bedrock/{model_id}",
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=MAX_TOKENS,
            )
        except Exception as error:  # noqa: BLE001 - report every failure, then keep going
            failures += 1
            first_line = str(error).strip().splitlines()[0][:300]
            print(f"  FAILED  {type(error).__name__}: {first_line}")
            print(f"  sampling sent: {sampling_sent(recorder.body)}\n")
            continue

        seconds = time.perf_counter() - start
        usage = response.usage
        cost = response._hidden_params.get("response_cost") or 0.0
        total_cost += cost
        answer = (response.choices[0].message.content or "").strip().replace("\n", " ")
        print(f"  ok      answer {answer[:40]!r}  in {seconds:.1f}s")
        print(f"  tokens  {usage.prompt_tokens} in, {usage.completion_tokens} out   cost ${cost:.6f}")
        print(f"  sampling sent: {sampling_sent(recorder.body)}\n")

    print(f"Total cost: ${total_cost:.6f}")
    print("All models answered." if not failures else f"{failures} model(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
