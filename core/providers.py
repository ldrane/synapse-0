"""SYNAPSE-0 provider layer: one completion call for Groq and OpenAI-compatible clients.

No provider SDK is imported at module level, so `core` imports with no SDK
installed. The client family is inferred from the client class's module and,
for NVIDIA NIM, from the exact host of its `base_url`; parameters are mapped
per family, rate limits are retried with a capped backoff, request pacing is
process-wide, and token usage is returned for telemetry.
"""
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

# Models that rejected `temperature` with a 400: remembered process-wide so the
# next call never wastes a request on the same rejection.
_NO_TEMPERATURE_MODELS: set[str] = set()

_THINK = re.compile(r"\x3cthink\x3e.*?\x3c/think\x3e", re.DOTALL)
_BACKOFF_BASE_S = 2.0
_BACKOFF_MAX_RETRIES = 3
_NVIDIA_HOST = "integrate.api.nvidia.com"

# Pacing state is process-wide. One lock guards the last-attempt timestamp and
# the exhausted-rate-limit counter; the wait itself stays inside the lock so
# concurrent callers cannot both fire at the same instant.
_PACE_LOCK = threading.Lock()
_LAST_ATTEMPT_S: float | None = None
_RATE_LIMIT_FAILURES = 0
# Total seconds complete() has asked the process to sleep (pacing + backoff),
# counted as the requested duration so a monkeypatched sleep still counts.
_WAITED_SECONDS = 0.0


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


def family(client: Any) -> str:
    """'groq' for the Groq SDK; 'nvidia' for an OpenAI-compatible client whose
    base_url host is exactly integrate.api.nvidia.com; 'openai' otherwise."""
    module = type(client).__module__ or ""
    if module.split(".")[0] == "groq":
        return "groq"
    base_url = getattr(client, "base_url", None)
    if base_url is not None:
        try:
            host = urlparse(str(base_url)).hostname
        except ValueError:
            host = None
        if host == _NVIDIA_HOST:
            return "nvidia"
    return "openai"


def no_thinking(client: Any) -> str | None:
    """The reasoning setting that turns thinking off for this client family."""
    return "none" if family(client) in ("groq", "nvidia") else None


def _pace() -> None:
    """Wait out SYNAPSE_MIN_INTERVAL_S since the previous create() attempt."""
    global _LAST_ATTEMPT_S, _WAITED_SECONDS
    interval = float(os.environ.get("SYNAPSE_MIN_INTERVAL_S", "0") or "0")
    with _PACE_LOCK:
        if interval > 0 and _LAST_ATTEMPT_S is not None:
            wait = interval - (time.monotonic() - _LAST_ATTEMPT_S)
            if wait > 0:
                _WAITED_SECONDS += wait
                time.sleep(wait)
        _LAST_ATTEMPT_S = time.monotonic()


def rate_limit_failures() -> int:
    """Process-wide count of complete() calls that re-raised a rate limit."""
    with _PACE_LOCK:
        return _RATE_LIMIT_FAILURES


def waited_seconds() -> float:
    """Process-wide seconds complete() has asked the process to sleep.

    Counts pacing and rate-limit backoff as the duration passed to sleep (not
    wall-clock measured, so fake sleeps count exactly); thread-safe and
    monotonic."""
    with _PACE_LOCK:
        return _WAITED_SECONDS


def _add_wait(seconds: float) -> None:
    global _WAITED_SECONDS
    with _PACE_LOCK:
        _WAITED_SECONDS += seconds


def _named(exc: BaseException, name: str) -> bool:
    """True when the exception class (or any base) is named `name` — SDK-agnostic
    (Groq and OpenAI ship their own RateLimitError/BadRequestError classes)."""
    return any(cls.__name__ == name for cls in type(exc).__mro__)


def _backoff_delay(retry_index: int, already_slept: float, cap: float) -> float:
    """Exponential backoff with jitter, clamped so the TOTAL sleep stays <= cap."""
    delay = _BACKOFF_BASE_S * (2 ** retry_index) + random.uniform(0.0, 1.0)
    return max(0.0, min(delay, cap - already_slept))


def _to_completion(response: Any) -> Completion:
    choice = response.choices[0]
    text = _THINK.sub("", getattr(choice.message, "content", None) or "")
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    return Completion(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=getattr(choice, "finish_reason", None),
    )


def complete(client: Any, *, model: str, messages, max_tokens: int,
             temperature: float, reasoning_effort: str | None = None) -> Completion:
    """One completion call, parameter-mapped by client family.

    Groq takes `max_tokens` (+ `reasoning_effort` when set); NVIDIA NIM takes
    `max_completion_tokens` and maps `reasoning_effort="none"` to its chat
    template switch; other OpenAI-compatible clients take
    `max_completion_tokens` and never the Groq-only kwargs. `temperature` is
    omitted for models known to reject it. Every attempt, including rate-limit
    retries, waits out SYNAPSE_MIN_INTERVAL_S. Rate limits retry at most 3
    times with a capped exponential backoff; other errors propagate.
    """
    global _RATE_LIMIT_FAILURES
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    fam = family(client)
    if fam == "groq":
        kwargs["max_tokens"] = max_tokens
        if reasoning_effort is not None:
            if "gpt-oss" in model.lower():
                # GPT-OSS on Groq rejects "none" (lowest accepted is "low") and
                # cannot turn reasoning off, so hide its text instead.
                kwargs["reasoning_effort"] = (
                    "low" if reasoning_effort == "none" else reasoning_effort
                )
                kwargs["include_reasoning"] = False
            else:
                kwargs["reasoning_effort"] = reasoning_effort
    elif fam == "nvidia":
        kwargs["max_completion_tokens"] = max_tokens
        if reasoning_effort == "none":
            # NIM turns thinking off through the chat template, not a
            # reasoning_effort kwarg (which it would reject or ignore).
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["max_completion_tokens"] = max_tokens
    if model not in _NO_TEMPERATURE_MODELS:
        kwargs["temperature"] = temperature

    cap = float(os.environ.get("SYNAPSE_MAX_BACKOFF_S", "60"))
    retries = 0
    slept = 0.0
    while True:
        _pace()
        try:
            response = client.chat.completions.create(**kwargs)
            break
        except BaseException as exc:
            if _named(exc, "RateLimitError"):
                if retries >= _BACKOFF_MAX_RETRIES:
                    with _PACE_LOCK:
                        _RATE_LIMIT_FAILURES += 1
                    raise
                delay = _backoff_delay(retries, slept, cap)
                _add_wait(delay)
                time.sleep(delay)
                slept += delay
                retries += 1
                continue
            if (
                _named(exc, "BadRequestError")
                and "temperature" in kwargs
                and "temperature" in str(exc)
            ):
                # The model rejects `temperature`: remember it and retry once
                # without it. Any other BadRequestError propagates below.
                _NO_TEMPERATURE_MODELS.add(model)
                del kwargs["temperature"]
                continue
            raise
    return _to_completion(response)
