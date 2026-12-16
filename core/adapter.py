"""SYNAPSE-0 drop-in adapter: wrap any OpenAI/Groq-compatible client in ONE line.

    from core import SynapseClient
    client = SynapseClient(raw_client)          # <- your existing client

    resp = client.chat.completions.parse(       # <- your existing call, unchanged
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": "Extract the wire transfer data."},
                  {"role": "user", "content": "WIRE TX-99182: 12500.00 USD ..."}],
        response_format=WireTransfer,
    )
    parsed = resp.choices[0].message.parsed     # <- real Pydantic instance
    resp.synapse_meta                          # {"fast_path": True, "version": 2, ...}

Interception map:
- chat.completions.parse(response_format=Schema)  -> compiled + audited + healed
- beta.chat.completions.parse(response_format=Schema) -> same (official OpenAI path)
- chat.completions.create(...) -> PASSTHROUGH always (the real API shape; not intercepted)
- every other attribute (embeddings, models, moderations, ...) -> PASSTHROUGH

On Groq, `.parse()` does not exist on the SDK client; it is provided by SYNAPSE
here. On OpenAI it mirrors the official beta parse path.

Design notes:
- Engines are keyed by task_name (default: snake_case(Schema.__name__)); the same
  schema + different system prompt reuses the first engine (pass `synapse_task`
  to force distinct tasks sharing a schema).
- `reasoning_effort="none"` is Groq-specific and OpenAI clients reject it with a
  400; the adapter auto-detects Groq instances and passes None otherwise.
- Default state root is `.synapse/` (self-contained, gitignore-able).
"""
import json
import re
import time
from types import SimpleNamespace
from typing import Any, Callable

from pydantic import BaseModel

from core import providers
from core import telemetry as _telemetry
from core.engine import DEFAULT_MODEL_ID, SynapseEngine

DEFAULT_ROOT = ".synapse"


def _snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _extract_text(content: Any) -> str:
    """Last-user-message content: plain string or multimodal text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "\n".join(p for p in parts if p)
    raise TypeError(
        f"SynapseClient: unsupported message content type {type(content).__name__}"
    )


def _is_schema(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, BaseModel)


class SynapseParsedResponse:
    """Lightweight response compatible with the OpenAI parsed-completion shape,
    plus SYNAPSE execution metadata."""

    def __init__(self, schema: type[BaseModel], result: dict, meta: dict):
        self.choices = [
            SimpleNamespace(
                index=0,
                finish_reason="stop",
                message=SimpleNamespace(
                    parsed=schema(**result),
                    content=json.dumps(result, ensure_ascii=False),
                ),
            )
        ]
        self.synapse_meta = meta


class _Completions:
    def __init__(self, client: "SynapseClient"):
        self._client = client

    def parse(self, *args, **kwargs):
        return self._client._extract(*args, **kwargs)

    def create(self, *args, **kwargs):
        # `create` is the raw API shape; only `parse` (and beta...parse) are
        # intercepted. A Pydantic schema in `response_format` changes nothing.
        return self._client._raw.chat.completions.create(*args, **kwargs)


class _Chat:
    def __init__(self, client: "SynapseClient"):
        self.completions = _Completions(client)


class _Beta:
    """Official OpenAI entrypoint (client.beta.chat.completions.parse)."""

    def __init__(self, client: "SynapseClient"):
        self.chat = _Chat(client)


class SynapseClient:
    """Drop-in wrapper around any OpenAI/Groq-compatible chat client."""

    def __init__(
        self,
        raw_client: Any,
        *,
        root: str = DEFAULT_ROOT,
        model_id: str | None = None,
        heal_attempts: int = 3,
        heal_cooldown_k: int = 10,
        synthesizer_fn: Callable | None = None,
        oracle_fn: Callable | None = None,
        sampler_factory: Callable | None = None,
        engine_kwargs: dict | None = None,
    ):
        self._raw = raw_client
        self._root = root
        self._model_id = model_id
        self._heal_attempts = heal_attempts
        self._heal_cooldown_k = heal_cooldown_k
        self._synthesizer_fn = synthesizer_fn
        self._oracle_fn = oracle_fn
        self._engine_kwargs = engine_kwargs or {}
        if "sampler_obj" in self._engine_kwargs:
            # A shared Sampler across tasks violates per-task isolation (fingerprint
            # collisions + sampler_state rebinding). Use sampler_factory instead.
            raise ValueError(
                "SynapseClient: 'sampler_obj' in engine_kwargs would be SHARED "
                "across tasks — pass sampler_factory (fresh instance per engine)."
            )
        self._sampler_factory = sampler_factory
        # Groq and NVIDIA NIM need thinking off; other OpenAI-compatible
        # clients reject the Groq-only kwarg, so providers decides per family.
        self._reasoning_effort = providers.no_thinking(raw_client)
        self._engines: dict[str, SynapseEngine] = {}
        self.chat = _Chat(self)
        self.beta = _Beta(self)

    # -- interception -------------------------------------------------------

    def _extract(self, *args, **kwargs):
        model = kwargs.get("model")
        messages = kwargs.get("messages")
        schema = kwargs.get("response_format")
        task_name = kwargs.pop("synapse_task", None)

        if not _is_schema(schema):
            # parse() without a Pydantic schema: nothing compilable -> passthrough.
            return self._raw.chat.completions.parse(*args, **kwargs)
        if not messages:
            raise ValueError("SynapseClient: 'messages' is required for structured extraction")

        system_msgs = [m.get("content", "") for m in messages if m.get("role") == "system"]
        task_description = (
            _extract_text(system_msgs[0])
            if system_msgs
            else (schema.__doc__ or f"Extract structured data according to {schema.__name__}.")
        )
        user_msgs = [m for m in messages if m.get("role") == "user"]
        if not user_msgs:
            raise ValueError("SynapseClient: a 'user' message is required for structured extraction")
        raw_text = _extract_text(user_msgs[-1].get("content"))
        task_name = task_name or _snake_case(schema.__name__)

        engine = self._engine_for(schema, task_name, task_description)
        if model and engine.model_id != model:
            engine.model_id = model  # honor the per-call model kwarg

        t0 = time.perf_counter()
        before_hits, before_saved = engine.telemetry_.fast_path_snapshot()
        result = engine.execute(raw_text)
        latency_ms = (time.perf_counter() - t0) * 1000
        after_hits, after_saved = engine.telemetry_.fast_path_snapshot()

        meta = {
            "task": task_name,
            "fast_path": after_hits > before_hits,
            "version": engine.live_version(),
            "latency_ms": round(latency_ms, 3),
            "tokens_saved": after_saved - before_saved,
        }
        return SynapseParsedResponse(schema, result, meta)

    # -- engine registry ------------------------------------------------------

    def _engine_for(self, schema: type[BaseModel], task_name: str, task_description: str) -> SynapseEngine:
        engine = self._engines.get(task_name)
        if engine is None:
            kwargs = dict(self._engine_kwargs)
            if self._sampler_factory is not None and "sampler_obj" not in kwargs:
                # Fresh Sampler per engine: per-task isolation.
                kwargs["sampler_obj"] = self._sampler_factory()
            engine = SynapseEngine(
                task_name,
                schema,
                task_description,
                root=self._root,
                model_id=self._model_id or DEFAULT_MODEL_ID,
                client=self._raw,
                reasoning_effort=self._reasoning_effort,
                synthesizer_fn=self._synthesizer_fn,
                oracle_fn=self._oracle_fn,
                heal_attempts=self._heal_attempts,
                heal_cooldown_k=self._heal_cooldown_k,
                **kwargs,
            )
            self._engines[task_name] = engine
        return engine

    # -- aggregate observability ----------------------------------------------

    def summary(self) -> dict:
        per_task = {name: eng.telemetry_.summary() for name, eng in self._engines.items()}
        totals = dict(requests=0, fast=0, audits=0, fb=0, hard=0, tokens=0, usd=0.0)
        priced = False
        for s in per_task.values():
            totals["requests"] += s["total_requests"]
            totals["fast"] += s["fast_path_hits"]
            totals["audits"] += s["shadow_audits_run"]
            totals["fb"] += s["fallback_served"]
            totals["hard"] += s["hard_failures"]
            totals["tokens"] += s["estimated_tokens_saved"]
            usd = s["estimated_usd_saved"]
            if usd is not None:
                totals["usd"] += usd
                priced = True
        totals["usd"] = round(totals["usd"], 6) if priced else None
        totals["zero_llm_ratio"] = (
            totals["fast"] / totals["requests"] if totals["requests"] else 0.0
        )
        return {"tasks": per_task, "total": totals}

    def telemetry_table(self) -> str:
        return _telemetry.consolidated_table(
            {name: eng.telemetry_.summary() for name, eng in self._engines.items()}
        )

    # -- everything else passes through to the raw client ----------------------

    def __getattr__(self, name: str):
        # Only called when normal lookup fails: embeddings, models, moderations,
        # files, ... all forward transparently to the wrapped client.
        return getattr(self.__dict__.get("_raw"), name)
