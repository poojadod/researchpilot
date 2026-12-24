"""Tracing (Phase 5): send every agent step, model call and tool call to Langfuse.

A trace is one question's whole run as a tree: the planner, each search agent with its
model calls and tool calls, rank_papers, the writer, and so on, each with its time,
tokens and errors. Langfuse stores and shows these trees.

How the pieces fit:
- OpenTelemetry is the standard way programs report what they're doing, as "spans"
  (one timed step each, nested inside each other).
- Langfuse's client sets itself up as OpenTelemetry's tracer provider and sends the
  spans to your Langfuse project.
- OpenInference's GoogleADKInstrumentor hooks into ADK and opens a span for every agent,
  model call and tool call, so no agent needs logging code of its own.

Tracing is on only when the three Langfuse settings are in .env (LANGFUSE_PUBLIC_KEY,
LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL). Without them, as in the tests, nothing here
does anything. Set LANGFUSE_TRACING_ENABLED=false to switch it off with the keys set.

Traces hold the prompts, the replies and the papers' abstracts. Keep the Langfuse
project private: Semantic Scholar's abstracts must not be published.
"""

import logging
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SETTINGS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
# Which .env setting holds each role's model, recorded on every benchmark trace.
MODEL_SETTINGS = {
    "pipeline": ("PLANNER_MODEL", "SEARCH_MODEL", "WRITER_MODEL", "REVISER_MODEL", "CHECKER_MODEL"),
    "baseline": ("BASELINE_MODEL",),
}

_started: bool | None = None


def tracing_wanted() -> bool:
    """Whether all three Langfuse settings are set and tracing isn't switched off."""
    switched_off = os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() in ("false", "0", "no")
    return not switched_off and all(os.environ.get(name) for name in SETTINGS)


def start_tracing() -> bool:
    """Turn tracing on, once per program, if Langfuse is configured. Returns whether it is on.

    Order matters: the Langfuse client first, so it becomes the tracer provider, then the
    ADK instrumentor, which sends its spans to that provider. Calling it again does nothing.
    """
    global _started
    if _started is not None:
        return _started
    _started = False
    if not tracing_wanted():
        log.info("Tracing is off: the Langfuse settings aren't all set.")
        return False
    from langfuse import get_client
    from openinference.instrumentation.google_adk import GoogleADKInstrumentor

    get_client()
    GoogleADKInstrumentor().instrument()
    _started = True
    log.info("Tracing to Langfuse is on.")
    return True


def git_commit() -> str:
    """The short id of the code's current commit, with "+changes" if files were edited since."""
    folder = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()
        edited = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}+changes" if edited else commit


def trace_details(system: str, question_id: str) -> dict[str, Any]:
    """The labels for one benchmark question's trace: name, tags and metadata.

    Langfuse keeps each metadata value to 200 characters, so each model id is its own key.
    """
    models = {name.lower(): os.environ.get(name, "unset") for name in MODEL_SETTINGS.get(system, ())}
    return {
        "trace_name": f"{system} {question_id}",
        "tags": [system, question_id, "benchmark"],
        "metadata": {"system": system, "question": question_id, "git_commit": git_commit(), **models},
    }


class _NoTrace:
    """Stands in for a trace when tracing is off, so callers needn't check."""

    def update(self, **_: Any) -> None:
        """Do nothing."""


@contextmanager
def question_trace(system: str, question: dict[str, Any]) -> Iterator[Any]:
    """One trace per benchmark question, labelled with the system, question id, commit and models.

    Everything the run does inside the `with` block nests under it. The caller can record
    the result with `trace.update(output=...)`. When tracing is off it yields a stand-in.
    """
    if not start_tracing():
        yield _NoTrace()
        return
    from langfuse import get_client, propagate_attributes

    details = trace_details(system, question["id"])
    root = get_client().start_as_current_observation(name=details["trace_name"], as_type="span", input=question["question"])
    with root as span, propagate_attributes(**details):
        yield span


def flush() -> None:
    """Send any traces still waiting, before the program ends."""
    if _started:
        from langfuse import get_client

        get_client().flush()
