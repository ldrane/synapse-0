"""SYNAPSE-0 engine: domain-agnostic compilation unit (SDK surface).

A SynapseEngine binds one task (name + Pydantic schema + description) to the
full trust stack — sandbox, registry, loader, auditor,
sampler, telemetry, vault — instantiated per task with zero cross-task state.
Any BaseModel defines a task; prompts (synthesis and oracle) are generated
dynamically from schema.model_fields.

Public SDK entry point:

    @crystallize(schema=AccessLog)
    def parse_access_log(raw_text: str) -> dict:
        \"\"\"Extract status, latency, method and error flag from a log line.\"\"\"

    result = parse_access_log("GET /api 200 34ms")   # cold-start synthesizes v1

Lifecycle: cold start (first request synthesizes v1) -> hot path (zero-LLM)
-> adaptive shadow audit -> self-heal with oracle ground truth -> fail-safe
fallback (oracle answer served when healing cannot converge).
"""
import functools
import json
import os
import random
import re
import threading
import time
import warnings
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from core import auditor, portfolio, providers, registry, sampler, sandbox, telemetry
from core.loader import TaskLoader
from core.vault import Vault

FENCE = "`" * 3
DEFAULT_MODEL_ID = "qwen/qwen3.8-27b"


class SynapseFallbackError(RuntimeError):
    """Heal failed and the oracle could not produce a valid answer."""


def _field_spec(schema: type[BaseModel]) -> str:
    """Schema-driven field specification for synthesis/oracle prompts."""
    lines = []
    for name, field in schema.model_fields.items():
        ann = getattr(field.annotation, "__name__", str(field.annotation))
        line = f'- "{name}": {ann}'
        if field.description:
            line += f"  # {field.description}"
        lines.append(line)
    return "\n".join(lines)


def _infer_numeric_fields(schema: type[BaseModel]) -> list[str]:
    """int/float schema fields (bools excluded — they are not numeric tokens)."""
    fields = []
    for name, field in schema.model_fields.items():
        ann = field.annotation
        if (
            isinstance(ann, type)
            and issubclass(ann, (int, float))
            and not issubclass(ann, bool)
        ):
            fields.append(name)
    return fields


def _infer_text_fields(schema: type[BaseModel], excluded: set[str]) -> list[str]:
    """Plain str fields minus excluded/derived fields and NON_LITERAL_FIELDS.

    NON_LITERAL_FIELDS names normalized labels (e.g. a country code mapped from
    a phrase); their value is correct without appearing literally in the text."""
    non_literal = set(getattr(schema, "NON_LITERAL_FIELDS", ()) or ())
    return [
        name
        for name, field in schema.model_fields.items()
        if field.annotation is str
        and name not in excluded
        and name not in non_literal
    ]


def _sanitize_identifier(name: str) -> str:
    ident = re.sub(r"\W", "_", name)
    if not ident or ident[0].isdigit():
        ident = f"task_{ident}"
    return ident


# Ordered so a specific gate prefix wins over its generic parent (G2 start is
# also a G2 regression). Everything unmatched is an unclassified rejection.
_REJECTION_PREFIXES = (
    ("empty synthesis response", "empty"),
    ("G0 (AST policy):", "G0_ast"),
    ("G1: candidate exceeded the sandbox timeout", "G1_timeout"),
    ("G1 runtime:", "G1_runtime"),
    ("G1 schema violation:", "G1_schema"),
    ("G1 (occurrence):", "G1_occurrence"),
    ("G1 (ground truth):", "G1_ground_truth"),
    ("G2 regression: candidate worker failed to start", "G2_start"),
    ("G2 regression:", "G2_regression"),
)


def classify_rejection(feedback: str) -> str:
    """Map a `_validate_candidate` rejection message to its reason class.

    Keyed off the exact gate prefixes the validator emits; an unknown message
    is `other` so a new gate cannot silently disappear from the counters."""
    text = feedback or ""
    for prefix, reason in _REJECTION_PREFIXES:
        if text.startswith(prefix):
            return reason
    return "other"


class SynapseEngine:
    """One compilable task: schema in, trusted zero-token execution out."""

    def __init__(
        self,
        task_name: str,
        schema: type[BaseModel],
        task_description: str,
        *,
        numeric_fields: list[str] | None = None,
        exclude_fields: list[str] | None = None,
        text_fields: list[str] | None = None,
        root: str = ".",
        artifacts_dir: str | None = None,
        vault_path: str | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        client: Any = None,
        synthesis_client: Any = None,
        synthesis_model_id: str | None = None,
        sampler_obj: "sampler.Sampler | None" = None,
        telemetry_obj: "telemetry.Telemetry | None" = None,
        oracle_fn: Callable[[str], dict] | None = None,
        synthesizer_fn: Callable[[str, str | None], str] | None = None,
        heal_attempts: int = 3,
        heal_cooldown_k: int = 10,
        heal_strategy: str = "portfolio",
        give_up_after: int = 2,
        synthesis_max_tokens: int = 1600,
        persist_sampler_state: bool = True,
        sampler_state_path: str | None = None,
        reasoning_effort: str | None = "none",
        isolation: str = "process",
        hot_path_timeout_ms: int = 100,
    ):
        if heal_strategy not in ("rewrite", "portfolio"):
            raise ValueError(
                f"unknown heal_strategy: {heal_strategy!r} (expected 'rewrite' or 'portfolio')"
            )
        if synthesis_max_tokens <= 0:
            raise ValueError(
                f"synthesis_max_tokens must be positive, got {synthesis_max_tokens!r}"
            )
        if (synthesis_client is None) != (synthesis_model_id is None):
            raise ValueError(
                "synthesis_client and synthesis_model_id must be given together "
                f"(got client={synthesis_client!r}, model={synthesis_model_id!r})"
            )
        self.task_name = task_name
        self.func_name = _sanitize_identifier(task_name)
        self.schema = schema
        self.task_description = (task_description or "").strip()
        self.root = root
        self.artifacts_dir = artifacts_dir or f"artifacts/{self.func_name}"
        self.vault_path = vault_path or os.path.join(root, f"vault_{self.func_name}.json")
        self.model_id = model_id
        self.heal_attempts = heal_attempts
        self.heal_strategy = heal_strategy
        self.give_up_after = int(give_up_after)
        # A parser needs room to be written: the fixed 900-token budget cut off
        # valid parsers and sent their requests back to the model.
        self.synthesis_max_tokens = synthesis_max_tokens

        self._client = client
        # Optional split: a stronger model writes the parser once while the
        # main model answers and audits every day.
        self._synthesis_client = synthesis_client
        self.synthesis_model_id = synthesis_model_id
        self._external_oracle = oracle_fn
        self._external_synthesizer = synthesizer_fn
        # Per-call synthesis outcome, read by _judge_candidate right after
        # `_synthesize` returns: a completion cut at the token budget must be
        # reported as truncated, not as an empty response.
        self._last_synthesis_truncated = False
        self._last_synthesis_completion_tokens = 0

        # Occurrence contract: numeric fields (auto-inferred) minus derived/excluded.
        # DERIVED_FIELDS are auto-excluded: they are system-computed and never
        # occur literally in the text — requiring their appearance is always
        # a false violation (drop-in users must not have to remember this).
        base = numeric_fields if numeric_fields is not None else _infer_numeric_fields(schema)
        excluded = set(exclude_fields or []) | set(getattr(schema, "DERIVED_FIELDS", ()) or ())
        self.occurrence_fields = [f for f in base if f not in excluded]

        # Text provenance: plain str fields must occur as whole words in the
        # input. Normalized labels opt out through NON_LITERAL_FIELDS.
        if text_fields is None:
            self.text_fields = _infer_text_fields(schema, excluded)
        else:
            self.text_fields = list(text_fields)
        self.required_text = {
            name
            for name in self.text_fields
            if name in schema.model_fields
            and schema.model_fields[name].is_required()
        }

        self.sampler_ = sampler_obj if sampler_obj is not None else sampler.Sampler()
        self.telemetry_ = telemetry_obj if telemetry_obj is not None else telemetry.Telemetry()
        self.vault_ = Vault(self.vault_path)
        # Portfolio mode persists fingerprint -> part routes beside the artifact;
        # rewrite mode never creates or reads this file.
        self.route_store: portfolio.RouteStore | None = (
            portfolio.RouteStore(os.path.join(root, f"routes_{self.func_name}.json"))
            if heal_strategy == "portfolio"
            else None
        )
        # A portfolio promote must keep every other bucket's evidence; the hook
        # reads the healed fingerprint and the part it was routed to from here
        # and clears them.
        self._portfolio_promote_fp: str | None = None
        self._portfolio_promote_part: int | None = None
        self._portfolio_sources_cache: list[str] | None = None
        # Probe-bound layouts stay force-audited until one audit answers
        # (a clean match or a divergence); rejected/unavailable is not evidence.
        self._audit_pending: set[str] = set()
        if isolation not in ("process", "inprocess"):
            raise ValueError(
                f"unknown isolation: {isolation!r} (expected 'process' or 'inprocess')"
            )
        self.isolation = isolation
        self.hot_path_timeout_ms = hot_path_timeout_ms
        if isolation == "inprocess":
            warnings.warn(
                "inprocess isolation: promoted code runs with full builtins; "
                "trusted code only",
                RuntimeWarning,
                stacklevel=2,
            )
        self.loader_ = TaskLoader(
            self._resolve_live_artifact, self.func_name,
            isolation=isolation, timeout_ms=hot_path_timeout_ms,
        )
        # Per-engine re-entrant lock: serializes cold start and heal so racing
        # threads synthesize once and heal one at a time.
        self._lock = threading.RLock()
        self.heal_cooldown_k = heal_cooldown_k  # <= 0 disables the breaker
        # LLM call shaping: reasoning_effort is Groq-specific ("none"); None
        # omits the kwarg for generic OpenAI-compatible clients (they 400 on it).
        self.reasoning_effort = reasoning_effort

        # Sampler state persistence, bound to the live artifact version:
        # restores steady-state trust across process restarts; a version
        # change (promote/rollback) discards it and persists a clean state.
        if sampler_state_path is not None:
            self._sampler_state_path = sampler_state_path
        elif persist_sampler_state:
            self._sampler_state_path = os.path.join(root, self.artifacts_dir, "sampler_state.json")
        else:
            self._sampler_state_path = None
        self._sampler_version = self.live_version()
        if self._sampler_state_path and self._sampler_version is not None:
            restored = self.sampler_.load(self._sampler_state_path, self._sampler_version)
            if restored:
                print(f"[sampler] state restored for v{self._sampler_version} (no re-burn-in).")
            # Bind persistence under this version (persists restored/clean state).
            self.sampler_.attach_state(self._sampler_state_path, self._sampler_version)

        # Global broadcast for the loader cache (cheap, rare) + version-aware
        # sampler lifecycle: reacts only to this task's version changes.
        registry.add_on_change(self.loader_.invalidate)
        registry.add_on_change(self._on_version_change)

    # -- introspection -------------------------------------------------------

    def live_version(self) -> int | None:
        return registry.live_version(root=self.root, artifacts_dir=self.artifacts_dir)

    def _on_version_change(self) -> None:
        """Version-aware sampler lifecycle: reset only when this task's live
        version changed (other tasks' promotes must not touch our state).
        Re-binds persistence to the new version with a clean state.

        A portfolio heal is the exception: only the healed layout's bucket and
        the pooled evidence of the part it was routed to are forgotten, so every
        untouched part keeps its audit evidence."""
        current = self.live_version()
        if current == self._sampler_version:
            return
        self._sampler_version = current
        self.loader_.invalidate()
        self._portfolio_sources_cache = None
        healed_fp = self._portfolio_promote_fp
        healed_part = self._portfolio_promote_part
        self._portfolio_promote_fp = None
        self._portfolio_promote_part = None
        self.sampler_.detach_state()
        if healed_fp is not None:
            self.sampler_.forget(healed_fp)
            # The part's pooled evidence was earned partly on this layout, so a
            # layout moved off it invalidates that pool.
            if healed_part is not None:
                self.sampler_.forget(self._part_key(healed_part))
        else:
            self.sampler_.reset()
        if self._sampler_state_path and current is not None:
            self.sampler_.attach_state(self._sampler_state_path, current)

    def _resolve_live_artifact(self) -> str:
        """TaskLoader resolver: path of the current live versioned artifact
        (consulted only on cache misses)."""
        live = self.live_version()
        if live is None:
            raise FileNotFoundError(
                f"task {self.task_name!r}: no compiled artifact yet (cold start pending)"
            )
        return os.path.join(self.root, self.artifacts_dir, f"pipeline_v{live}.py")

    def close(self) -> None:
        """Stop the isolation worker so no child process outlives the engine."""
        self.loader_.invalidate()

    # -- prompt builders (schema-driven, testable) ---------------------------

    def build_synthesis_prompt(self, raw_text: str, feedback: str | None = None,
                               reference_inputs: list[str] | None = None) -> str:
        refs = ""
        if reference_inputs:
            refs = (
                "\nEXISTING INPUTS THAT MUST KEEP WORKING (your fix must handle "
                "these AND the failing input):\n"
                + "\n".join(f'"{r}"' for r in reference_inputs) + "\n"
            )
        return f"""
You are a neuro-symbolic program synthesis engine.
TASK: {self.task_description}

Generate ONLY a clean, self-contained Python function named `{self.func_name}(raw_text: str) -> dict`
that parses arbitrary strings with identical semantics and returns a dictionary with:
{_field_spec(self.schema)}

EXAMPLE INPUT:
\"\"\"{raw_text}\"\"\"
{refs}{f"PREVIOUS ATTEMPT FEEDBACK (fix this): {feedback}" if feedback else ""}
STRICT CONSTRAINTS:
1. Rely exclusively on the standard library (re, basic math, primitive types).
2. No comments, no docstrings, no explanations.
3. Return ONLY executable Python source code wrapped within {FENCE}python and {FENCE}.
"""

    def build_oracle_prompt(self, raw_text: str) -> str:
        derived = set(getattr(self.schema, "DERIVED_FIELDS", ()) or ())
        lines = []
        for name, field in self.schema.model_fields.items():
            ann = getattr(field.annotation, "__name__", str(field.annotation))
            line = f'- "{name}": {ann}'
            if name in derived:
                line += "  (computed by the system — you may omit it)"
            elif field.description:
                line += f"  # {field.description}"
            lines.append(line)
        return f"""
Extract the structured fields from the text below.
Return ONLY a JSON object with exactly these keys:
{chr(10).join(lines)}
Rules: use 0 for absent numeric fields; respect negations.

TEXT:
\"\"\"{raw_text}\"\"\"
"""

    # -- LLM wiring (lazy client; injectable for offline tests) -------------

    def _get_client(self):
        if self._client is None:
            import os

            from dotenv import load_dotenv
            from groq import Groq

            load_dotenv()
            self._client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        return self._client

    def _chat(self, messages: list, *, max_tokens: int,
              temperature: float = 0.0,
              kind: str = "oracle") -> providers.Completion:
        """One completion through the provider layer: family-aware parameters
        and a capped rate-limit backoff (no provider SDK import here). Every
        provider call records its measured token usage under `kind`."""
        if kind == "synthesis" and self._synthesis_client is not None:
            # Synthesis goes to the split model with its own family's setting;
            # the main client's reasoning choice must not leak across.
            client = self._synthesis_client
            model = self.synthesis_model_id
            reasoning_effort = providers.no_thinking(client)
        else:
            client = self._get_client()
            model = self.model_id
            reasoning_effort = self.reasoning_effort
        completion = providers.complete(
            client,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        self.telemetry_.record_llm_usage(
            kind, completion.prompt_tokens, completion.completion_tokens
        )
        return completion

    def _synthesize(self, raw_text: str, feedback: str | None = None,
                    reference_inputs: list[str] | None = None,
                    temperature: float = 0.0) -> str:
        """Schema-driven synthesis/heal: the LLM writes the deterministic parser."""
        if self._external_synthesizer is not None:
            self._last_synthesis_truncated = False
            self._last_synthesis_completion_tokens = 0
            return self._external_synthesizer(raw_text, feedback)
        completion = self._chat(
            [{"role": "user", "content": self.build_synthesis_prompt(raw_text, feedback, reference_inputs)}],
            max_tokens=self.synthesis_max_tokens,
            temperature=temperature,
            kind="synthesis",
        )
        self._last_synthesis_completion_tokens = int(completion.completion_tokens or 0)
        if completion.finish_reason == "length":
            self._last_synthesis_truncated = True
            return ""
        self._last_synthesis_truncated = False
        raw = completion.text
        match = re.search(rf"{FENCE}python(.*?){FENCE}", raw, re.DOTALL)
        return match.group(1).strip() if match else raw.strip()

    def _oracle(self, raw_text: str) -> dict:
        """Schema-driven oracle: pure JSON extraction (never code synthesis)."""
        if self._external_oracle is not None:
            return self._external_oracle(raw_text)
        completion = self._chat(
            [{"role": "user", "content": self.build_oracle_prompt(raw_text)}],
            max_tokens=300,
            temperature=0.0,
        )
        raw = completion.text
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("oracle did not return a JSON object")
        return json.loads(match.group(0))

    # -- gates ----------------------------------------------------------------

    def _sandboxed_executor(self, code: str) -> Callable[[str], dict]:
        def run(raw_text: str) -> dict:
            return sandbox.safe_execute(code, self.func_name, raw_text, mode="process")
        return run

    def _provenance_violations(self, raw_text: str, out: Any) -> list[str]:
        """Tier-1 provenance at every gate: numbers and plain text must come
        from the input. One helper keeps all gates on the same contract."""
        return (
            auditor.check_occurrence(
                raw_text, out, fields=self.occurrence_fields
            )
            + auditor.check_text_occurrence(
                raw_text, out, fields=self.text_fields,
                required=self.required_text,
            )
        )

    def _validate_candidate(self, code: str, failing_input: str,
                            expected: dict | None = None, skip_g2: bool = False):
        """G0 (AST policy) -> G1 (schema + occurrence + ground truth) -> G2 (vault)."""
        if not code:
            return False, "empty synthesis response"
        ok, msg = sandbox.validate_ast(code)
        if not ok:
            return False, f"G0 (AST policy): {msg}"
        try:
            res = sandbox.safe_execute(code, self.func_name, failing_input, mode="process")
        except sandbox.SandboxTimeoutError:
            return False, (
                "G1: candidate exceeded the sandbox timeout. If you are driving "
                "the engine from a script, guard it with `if __name__ == '__main__':` "
                "- spawn children re-import __main__ on macOS and can hang on it."
            )
        except (sandbox.SandboxExecError, sandbox.SandboxPolicyError) as e:
            # A candidate that raises (or names the wrong function) is just a
            # failed attempt, never an abort: hand the exception text back as
            # feedback so the next synthesis can fix it.
            return False, f"G1 runtime: {e}"
        if not isinstance(res, dict):
            return False, (
                f"G1 runtime: expected dict result, got {type(res).__name__}"
            )
        try:
            out = self.schema(**res)
        except ValidationError as e:
            return False, f"G1 schema violation:\nCANDIDATE OUTPUT: {res}\n{e}"
        violations = self._provenance_violations(failing_input, out)
        if violations:
            return False, "G1 (occurrence): " + "; ".join(violations)
        if expected is not None:
            diff = auditor.diff_result(
                res, expected,
                ignore_fields=getattr(self.schema, "DERIVED_FIELDS", ()) or (),
            )
            if diff:
                return False, (
                    "G1 (ground truth): candidate does not reproduce the oracle.\n"
                    f"CANDIDATE: {res}\nORACLE: {expected}\n" + "; ".join(diff)
                )
        cases = [] if skip_g2 else self.vault_.load()
        if cases:
            # G2: replay the whole vault in one persistent worker (not one spawn
            # per case). A worker that cannot start fails the candidate.
            try:
                worker = sandbox.SandboxWorker(
                    code, self.func_name, timeout_ms=self.hot_path_timeout_ms
                )
            except (sandbox.SandboxPolicyError, sandbox.SandboxExecError) as e:
                return False, f"G2 regression: candidate worker failed to start ({e})"
            try:
                failures = self.vault_.run_all(worker.call)
            finally:
                worker.close()
            if failures:
                return False, "G2 regression:\n" + "\n".join(failures)
        return True, ""

    # -- lifecycle ------------------------------------------------------------

    def _promote(self, code: str, reason: str) -> int:
        return registry.promote(
            code,
            reason=reason,
            root=self.root,
            artifacts_dir=self.artifacts_dir,
        )

    def _staggered_temperature(self, attempt: int) -> float:
        """Attempt 1 deterministic; retries escalate 0.15 -> 0.3 -> 0.4 cap so
        the model doesn't repeat the same failing regex on similar feedback."""
        return 0.0 if attempt <= 1 else min(0.4, 0.15 * (attempt - 1))

    def _judge_candidate(self, phase: str, code: str, raw_text: str,
                         expected: dict | None, skip_g2: bool = False) -> tuple[bool, str]:
        """Validate one synthesized candidate and record why it was rejected.

        A completion cut at the token budget never reaches the gates: it is
        reported to the model as truncation (and counted as such) so the next
        attempt asks for a shorter parser instead of a non-empty response."""
        if self._last_synthesis_truncated:
            feedback = (
                "synthesis was truncated at the token limit; return a shorter "
                "parser that fits the budget"
            )
            self.telemetry_.record_synthesis_rejection(
                phase, "truncated", feedback,
                completion_tokens=self._last_synthesis_completion_tokens,
            )
            return False, feedback
        ok, feedback = self._validate_candidate(code, raw_text, expected, skip_g2=skip_g2)
        if not ok:
            self.telemetry_.record_synthesis_rejection(
                phase, classify_rejection(feedback), feedback,
                completion_tokens=self._last_synthesis_completion_tokens,
            )
        return ok, feedback

    def _cold_start(self, raw_text: str) -> dict:
        """No live artifact: fetch oracle truth first, then synthesize v1 using
        this very request as the example. No valid truth -> no synthesis."""
        if self.heal_strategy == "portfolio":
            return self._cold_start_portfolio(raw_text)
        print(f"[cold-start] synthesizing v1 for task {self.task_name!r}...")
        expected = self._truth(raw_text)
        feedback = None
        for attempt in range(1, self.heal_attempts + 1):
            code = self._synthesize(raw_text, feedback,
                                    temperature=self._staggered_temperature(attempt))
            ok, feedback = self._judge_candidate("cold_start", code, raw_text, expected)
            if ok:
                version = self._promote(code, reason="cold-start synthesis")
                # The cold-start example becomes a regression case: G2 replays
                # it so a later heal cannot break the input v1 was built from.
                # It is stored as silver only after the promote succeeds.
                self.vault_.add(raw_text, expected, tier="silver")
                print(f"[cold-start] v{version} promoted; executing hot path.")
                return self._serve_guarded(raw_text, expected)
        print(f"[cold-start] failed after {self.heal_attempts} attempts.")
        return self._fallback(raw_text, expected)

    def _cold_start_portfolio(self, raw_text: str) -> dict:
        """Portfolio cold start: the first accepted parser becomes part 0 and
        this request's layout is bound to it."""
        print(f"[cold-start] synthesizing v1 portfolio for task {self.task_name!r}...")
        expected = self._truth(raw_text)
        fp = sampler.structural_fingerprint(raw_text)
        feedback = None
        for attempt in range(1, self.heal_attempts + 1):
            code = self._synthesize(raw_text, feedback,
                                    temperature=self._staggered_temperature(attempt))
            ok, feedback = self._judge_candidate("cold_start", code, raw_text, expected)
            if ok:
                composite = portfolio.compose(self.func_name, [code])
                version = self._promote(composite, reason="cold-start synthesis")
                self.route_store.bind(fp, 0)
                self.vault_.add(raw_text, expected, tier="silver")
                self._refresh_portfolio_counts()
                print(f"[cold-start] v{version} portfolio promoted; executing hot path.")
                return self._serve_part_guarded(raw_text, 0, expected)
        print(f"[cold-start] failed after {self.heal_attempts} attempts.")
        return self._fallback(raw_text, expected)

    def _heal(self, raw_text: str, issue: str, expected: dict | None) -> bool:
        feedback = issue
        if expected is not None:
            feedback = f"{issue}\nGROUND TRUTH to reproduce: {json.dumps(expected)}"
        # Reference examples come from disk (the 3 most recent vault cases), so
        # the multi-example context survives a restart instead of living only
        # in memory.
        reference_inputs = [case["input"] for case in self.vault_.load()[-3:]]
        for attempt in range(1, self.heal_attempts + 1):
            code = self._synthesize(
                raw_text, feedback,
                reference_inputs=reference_inputs,
                temperature=self._staggered_temperature(attempt),
            )
            ok, feedback = self._judge_candidate("heal", code, raw_text, expected)
            if ok:
                version = self._promote(
                    code, reason=f"heal: {issue.splitlines()[0][:80]}"
                )
                print(f"[heal] v{version} accepted on attempt {attempt}.")
                if expected is not None:
                    self.vault_.add(raw_text, expected, tier="silver")
                    print("[heal] case registered in vault as 'silver'.")
                self.telemetry_.record_heal(True)
                return True
        self.telemetry_.record_heal(False)
        return False

    # -- portfolio heal/hot path ---------------------------------------------

    def _portfolio_sources(self) -> list[str]:
        """The live artifact's original part sources (read once per version)."""
        if self._portfolio_sources_cache is None:
            with open(self._resolve_live_artifact(), "r", encoding="utf-8") as handle:
                sources = portfolio.sources_of(handle.read())
            if sources is None:
                raise RuntimeError(
                    "portfolio mode: the live artifact is not a composed portfolio"
                )
            self._portfolio_sources_cache = sources
        return list(self._portfolio_sources_cache)

    def _refresh_portfolio_counts(self) -> None:
        if self.route_store is None:
            return
        self.telemetry_.portfolio_routes = len(self.route_store.routes)
        if self.live_version() is None:
            self.telemetry_.portfolio_parts = 0
        else:
            self.telemetry_.portfolio_parts = len(self._portfolio_sources())

    def _serve_part_guarded(self, raw_text: str, part: int, expected: dict) -> dict:
        """Serve one routed part; fall back to the validated truth on failure."""
        try:
            res = self.loader_.get_extractor()(raw_text, part)
        except Exception:
            return expected
        return res if isinstance(res, dict) else expected

    def _tier_issue(self, raw_text: str, res: Any) -> str | None:
        """Tier-0 (schema) + Tier-1 (occurrence) for a part's result."""
        if not isinstance(res, dict):
            return (
                f"Runtime failure: extractor returned {type(res).__name__} "
                f"instead of a dict"
            )
        try:
            out = self.schema(**res)
        except (ValidationError, TypeError) as e:
            return str(e)
        violations = self._provenance_violations(raw_text, out)
        if violations:
            return "Tier-1 contract violation: " + "; ".join(violations)
        return None

    def _run_part(self, raw_text: str, part: int) -> tuple[Any, str | None, float]:
        extractor = self.loader_.get_extractor()
        t0 = time.perf_counter()
        try:
            res = extractor(raw_text, part)
        except Exception as e:
            return None, f"Runtime failure: {type(e).__name__}: {e}", (
                time.perf_counter() - t0
            ) * 1000
        return res, self._tier_issue(raw_text, res), (time.perf_counter() - t0) * 1000

    def _probe_parts(self, raw_text: str) -> tuple[int | None, Any, float]:
        """First existing part whose result passes Tier-0 and Tier-1."""
        extractor = self.loader_.get_extractor()
        for part in range(len(self._portfolio_sources())):
            t0 = time.perf_counter()
            try:
                res = extractor(raw_text, part)
            except Exception:
                # A part that cannot run this layout is simply not a fit; the
                # next part gets its chance (the final fallback is synthesis).
                continue
            latency_ms = (time.perf_counter() - t0) * 1000
            if self._tier_issue(raw_text, res) is None:
                return part, res, latency_ms
        return None, None, 0.0

    def _promote_portfolio(self, code: str, reason: str, healed_fp: str,
                           healed_part: int | None = None) -> int:
        """Promote a new composite; the version hook forgets the healed layout
        and the part it was routed to (when known)."""
        self._portfolio_promote_fp = healed_fp
        self._portfolio_promote_part = healed_part
        try:
            return self._promote(code, reason)
        finally:
            self._portfolio_promote_fp = None
            self._portfolio_promote_part = None

    def _portfolio_replay(self, fp: str, candidate: str) -> str | None:
        """G2 for portfolio heals: replay routed vault cases through the new
        composite, routing the healed layout to the candidate part."""
        parts = self._portfolio_sources()
        new_index = len(parts)
        composite = portfolio.compose(self.func_name, parts + [candidate])
        cases = self.vault_.load()
        if not cases:
            return None
        worker = None
        failures: list[str] = []
        try:
            worker = sandbox.SandboxWorker(
                composite, self.func_name, timeout_ms=self.hot_path_timeout_ms
            )
            for case in cases:
                case_fp = sampler.structural_fingerprint(case["input"])
                if case_fp == fp:
                    part_index = new_index
                else:
                    part_index = self.route_store.get(case_fp)
                    if part_index is None:
                        continue
                try:
                    res = worker.call(case["input"], part_index)
                except Exception as e:
                    failures.append(
                        f"case {case['input']!r}: {type(e).__name__}: {e}"
                    )
                    continue
                diff = auditor.diff_result(
                    res, case["expected"],
                    ignore_fields=getattr(self.schema, "DERIVED_FIELDS", ()) or (),
                )
                if diff:
                    failures.append(f"case {case['input']!r}: " + "; ".join(diff))
        finally:
            if worker is not None:
                worker.close()
        if failures:
            return "G2 regression:\n" + "\n".join(failures)
        return None

    def _heal_portfolio(self, raw_text: str, fp: str, issue: str,
                        expected: dict | None) -> bool:
        """Synthesize a part for this layout only; old parts never change."""
        feedback = issue
        if expected is not None:
            feedback = f"{issue}\nGROUND TRUTH to reproduce: {json.dumps(expected)}"
        same_fp = [
            case["input"]
            for case in self.vault_.load()
            if sampler.structural_fingerprint(case["input"]) == fp
        ]
        reference_inputs = same_fp[-3:]
        for attempt in range(1, self.heal_attempts + 1):
            code = self._synthesize(
                raw_text, feedback,
                reference_inputs=reference_inputs,
                temperature=self._staggered_temperature(attempt),
            )
            ok, feedback = self._judge_candidate(
                "heal", code, raw_text, expected, skip_g2=True
            )
            if ok:
                replay_issue = self._portfolio_replay(fp, code)
                if replay_issue is not None:
                    ok = False
                    feedback = replay_issue
                    self.telemetry_.record_synthesis_rejection(
                        "heal", classify_rejection(replay_issue), replay_issue,
                        completion_tokens=self._last_synthesis_completion_tokens,
                    )
            if ok:
                parts = self._portfolio_sources()
                composite = portfolio.compose(self.func_name, parts + [code])
                # Read the old route before the layout is re-bound to the new
                # part: the heal forgets that part's pooled evidence.
                old_part = self.route_store.get(fp)
                version = self._promote_portfolio(
                    composite,
                    reason=f"heal: {issue.splitlines()[0][:80]}",
                    healed_fp=fp,
                    healed_part=old_part,
                )
                self.route_store.bind(fp, len(parts))
                self._refresh_portfolio_counts()
                print(
                    f"[heal] v{version} accepted on attempt {attempt} "
                    f"(portfolio part {len(parts)})."
                )
                if expected is not None:
                    self.vault_.add(raw_text, expected, tier="silver")
                    print("[heal] case registered in vault as 'silver'.")
                self.telemetry_.record_heal(True)
                return True
        self.telemetry_.record_heal(False)
        return False

    def _truth(self, raw_text: str) -> dict:
        """Validated oracle truth for one input: oracle -> derive -> schema ->
        Tier-1 provenance. Any failure is an honest hard failure: no valid
        truth means no promote and no corrupt result."""
        try:
            raw = self._oracle(raw_text)
            # Derived fields are system-computed, never oracle-computed: the
            # oracle may botch a derived field while every extracted semantic
            # field is correct — derive rescues it before validation.
            deriver = getattr(self.schema, "derive", None)
            if callable(deriver):
                raw = deriver(dict(raw))
            out = self.schema(**raw)
        except Exception as e:
            self.telemetry_.record_hard_failure()
            raise SynapseFallbackError(
                f"task {self.task_name!r}: the oracle produced no valid "
                f"answer ({type(e).__name__})"
            ) from e
        # Provenance: oracle truth must be provable from the text, the same
        # Tier-1 numeric + text contract parsers pass. A hallucinated number or
        # invented text must never be compiled, stored as a regression case,
        # or served.
        violations = self._provenance_violations(raw_text, out)
        if violations:
            self.telemetry_.record_oracle_rejection()
            self.telemetry_.record_hard_failure()
            raise SynapseFallbackError(
                f"task {self.task_name!r}: oracle truth fails the occurrence "
                f"contract: " + "; ".join(violations)
            )
        return out.model_dump()

    def _serve_guarded(self, raw_text: str, expected: dict) -> dict:
        """Run the freshly promoted artifact; if it raises or returns a
        non-dict, serve the already-validated truth instead (closes the
        post-heal gap)."""
        try:
            res = self.loader_.get_extractor()(raw_text)
        except Exception:
            return expected
        return res if isinstance(res, dict) else expected

    def _fallback(self, raw_text: str, expected: dict | None) -> dict:
        """Fail-safe routing: healing cannot converge -> serve validated oracle
        truth. Never return a known-corrupt result."""
        if expected is None:
            expected = self._truth(raw_text)
        self.telemetry_.record_fallback()
        print("[fallback] serving oracle answer for this request (zero savings).")
        return expected

    # -- portfolio hot path ----------------------------------------------------

    @staticmethod
    def _part_key(part: int) -> str:
        """Sampler bucket holding a parser's pooled audit evidence."""
        return f"part:{part}"

    def _execute_portfolio(self, raw_text: str, fp: str, p: float) -> dict:
        """Route by fingerprint, probe existing parts, heal by adding a part."""
        self._refresh_portfolio_counts()
        store = self.route_store

        if store.is_llm_only(fp):
            self.telemetry_.llm_only_served += 1
            print(f"[llm-only] layout {fp} was given up; serving the oracle.")
            return self._fallback(raw_text, None)

        expected = None
        forced_audit = False
        part = store.get(fp)
        if part is not None:
            res, issue, latency_ms = self._run_part(raw_text, part)
        else:
            part, res, latency_ms = self._probe_parts(raw_text)
            if part is not None:
                store.bind(fp, part)
                self.telemetry_.probe_binds += 1
                self._refresh_portfolio_counts()
                self._audit_pending.add(fp)
                forced_audit = True
                issue = None
            else:
                res = None
                issue = "no compiled part handles this layout"

        if part is not None:
            # Audit evidence is pooled per parser: a routed request samples at
            # its part's rate, but a quarantined layout is always audited.
            p = (
                1.0
                if self.sampler_.is_quarantined(fp)
                else self.sampler_.probability(self._part_key(part))
            )

        pending_audit = part is not None and fp in self._audit_pending
        sampled = issue is None and (
            forced_audit or pending_audit or random.random() < p
        )
        if sampled:  # a new binding is always audited, whatever the sampler says
            rejected = False
            unavailable = False

            def _on_rejected() -> None:
                nonlocal rejected
                rejected = True
                self.telemetry_.record_oracle_rejection()

            def _on_unavailable() -> None:
                nonlocal unavailable
                unavailable = True
                self.telemetry_.record_audit_unavailable()

            t_oracle = time.perf_counter()
            ok, oracle_result, reason = auditor.shadow_audit(
                raw_text, res, sample_rate=1.0, oracle_fn=self._oracle,
                schema=self.schema, occurrence_fields=self.occurrence_fields,
                text_fields=self.text_fields, required_text=self.required_text,
                on_rejected=_on_rejected, on_unavailable=_on_unavailable,
            )
            self.telemetry_.record_shadow_audit((time.perf_counter() - t_oracle) * 1000)
            if ok:
                if not rejected and not unavailable:
                    # Evidence belongs to both the layout and the parser that
                    # served it (pooled per part).
                    self.sampler_.observe_clean(fp)
                    if part is not None:
                        self.sampler_.observe_clean(self._part_key(part))
                    # A clean match is evidence: the binding no longer needs
                    # to be force-audited.
                    self._audit_pending.discard(fp)
            else:
                self.telemetry_.record_divergence()
                # A valid oracle answer that disagrees is evidence too.
                self._audit_pending.discard(fp)
                layout_quarantined = self.sampler_.observe_divergence(fp)
                part_quarantined = (
                    self.sampler_.observe_divergence(self._part_key(part))
                    if part is not None
                    else False
                )
                if layout_quarantined or part_quarantined:
                    # A quarantine of either bucket is reported once.
                    self.telemetry_.record_quarantine()
                    print(f"[!] Bucket {fp} QUARANTINED — SPRT drift declared.")
                issue = f"Shadow audit divergence: {reason}"
                expected = oracle_result

        if issue:
            with self._lock:
                if store.is_llm_only(fp):
                    self.telemetry_.llm_only_served += 1
                    res = self._fallback(raw_text, expected)
                elif self.sampler_.heal_cooldown_active(fp):
                    res = self._fallback(raw_text, expected)
                    self.sampler_.decrement_heal_cooldown(fp)
                else:
                    if expected is None:
                        expected = self._truth(raw_text)
                    if self._heal_portfolio(raw_text, fp, issue, expected):
                        res = self._serve_part_guarded(
                            raw_text, self.route_store.get(fp), expected
                        )
                    else:
                        failures = store.record_failure(fp)
                        if self.give_up_after > 0 and failures >= self.give_up_after:
                            store.give_up(fp)
                            self.telemetry_.layouts_given_up += 1
                            print(
                                f"[give-up] layout {fp} failed {failures} heals; "
                                f"serving it from the LLM only."
                            )
                        elif self.heal_cooldown_k > 0:
                            self.sampler_.set_heal_cooldown(fp, self.heal_cooldown_k)
                            print(
                                f"[breaker] heal failed for bucket {fp}: fast-failover "
                                f"armed for the next {self.heal_cooldown_k} failing requests."
                            )
                        res = self._fallback(raw_text, expected)
        elif not sampled:
            # A probed binding is always audited, so it earns no fast-path credit
            # until a later request is served without an LLM call.
            self.telemetry_.record_fast_path(latency_ms)
        return res

    # -- hot path -------------------------------------------------------------

    def execute(self, raw_text: str) -> dict:
        # Follow promotes made by other processes before trusting any cache.
        self._on_version_change()

        fp = sampler.structural_fingerprint(raw_text)
        p = self.sampler_.probability(fp)
        self.telemetry_.record_request()

        if self.live_version() is None:
            # One cold start per task: re-check under the lock, so threads that
            # lost the race continue on the hot path instead of synthesizing.
            with self._lock:
                if self.live_version() is None:
                    return self._cold_start(raw_text)

        if self.heal_strategy == "portfolio":
            return self._execute_portfolio(raw_text, fp, p)

        extractor = self.loader_.get_extractor()
        t0 = time.perf_counter()
        try:
            res = extractor(raw_text)
            issue = None
        except Exception as e:  # a parser crash must never reach the caller
            res = None
            issue = f"Runtime failure: {type(e).__name__}: {e}"
        latency_ms = (time.perf_counter() - t0) * 1000  # fast-path ledger only

        expected = None
        if issue is None and not isinstance(res, dict):
            issue = (
                f"Runtime failure: extractor returned {type(res).__name__} "
                f"instead of a dict"
            )
        if issue is None:
            try:
                out = self.schema(**res)  # Tier-0: types/ranges + model contracts
                violations = self._provenance_violations(
                    raw_text, out
                )  # Tier-1 (numeric + text)
                if violations:
                    issue = "Tier-1 contract violation: " + "; ".join(violations)
            except (ValidationError, TypeError) as e:
                # TypeError == a non-mapping candidate result: still Tier-0.
                issue = str(e)

        sampled = issue is None and random.random() < p
        if sampled:  # Tier-2: the sampler already made the decision
            rejected = False
            unavailable = False

            def _on_rejected() -> None:
                nonlocal rejected
                rejected = True
                self.telemetry_.record_oracle_rejection()

            def _on_unavailable() -> None:
                nonlocal unavailable
                unavailable = True
                self.telemetry_.record_audit_unavailable()

            t_oracle = time.perf_counter()
            ok, oracle_result, reason = auditor.shadow_audit(
                raw_text, res, sample_rate=1.0, oracle_fn=self._oracle,
                schema=self.schema, occurrence_fields=self.occurrence_fields,
                text_fields=self.text_fields, required_text=self.required_text,
                on_rejected=_on_rejected, on_unavailable=_on_unavailable,
            )
            self.telemetry_.record_shadow_audit((time.perf_counter() - t_oracle) * 1000)
            if ok:
                if not rejected and not unavailable:
                    self.sampler_.observe_clean(fp)
                # A rejected or unavailable answer is neither clean nor
                # divergent evidence, and the request already spent an oracle
                # call: it is not a fast path.
            else:
                self.telemetry_.record_divergence()
                if self.sampler_.observe_divergence(fp):
                    self.telemetry_.record_quarantine()
                    print(f"[!] Bucket {fp} QUARANTINED — SPRT drift declared.")
                issue = f"Shadow audit divergence: {reason}"
                expected = oracle_result

        if issue:
            # Heal/fallback serialized per engine: racing threads never run two
            # heals for the same task at once.
            with self._lock:
                if self.sampler_.heal_cooldown_active(fp):
                    # Circuit breaker active: fast-failover to the oracle (exactly
                    # one LLM call — the audit already produced `expected`, or the
                    # fallback fetches it on demand), skipping the heal loop.
                    res = self._fallback(raw_text, expected)
                    self.sampler_.decrement_heal_cooldown(fp)
                else:
                    if expected is None:
                        # Tier-0/Tier-1/runtime issue: fetch validated truth before
                        # any synthesis. A request fetches truth at most once (a
                        # shadow audit's answer counts). A failure
                        # here propagates as SynapseFallbackError (hard failure).
                        expected = self._truth(raw_text)
                    if self._heal(raw_text, issue, expected):
                        res = self._serve_guarded(raw_text, expected)
                    else:
                        if self.heal_cooldown_k > 0:
                            self.sampler_.set_heal_cooldown(fp, self.heal_cooldown_k)
                            print(
                                f"[breaker] heal failed for bucket {fp}: fast-failover "
                                f"armed for the next {self.heal_cooldown_k} failing requests."
                            )
                        res = self._fallback(raw_text, expected)
        elif not sampled:
            self.telemetry_.record_fast_path(latency_ms)
        return res


def crystallize(
    schema: type[BaseModel],
    task_name: str | None = None,
    task_description: str | None = None,
    **engine_kwargs,
) -> Callable:
    """Decorate a task declaration into a self-compiling, self-healing function.

    The body is never executed — you DECLARE the task (name, docstring,
    schema); the engine synthesizes the deterministic implementation, audits
    it against the oracle, and heals it under the sandbox policy.
    """
    def decorator(fn):
        engine = SynapseEngine(
            task_name or fn.__name__,
            schema,
            task_description or (fn.__doc__ or f"Parse input according to {schema.__name__}."),
            **engine_kwargs,
        )

        @functools.wraps(fn)
        def wrapper(raw_text: str):
            return engine.execute(raw_text)

        wrapper.engine = engine  # escape hatch: telemetry, vault, live_version
        return wrapper

    return decorator
