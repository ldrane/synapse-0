"""SYNAPSE-0 live evaluation harness.

This harness produces the numbers the README may cite: a real model writes,
audits and heals every parser on a corpus that no parser was co-written with.
It streams the evaluation corpus (`benchmarks/eval_corpus/`) through two
lanes on the same model and the same records:

- SYNAPSE lane: `SynapseClient.chat.completions.parse(...)`, so synthesis,
  provenance checks, shadow audits, healing and fail-safe routing all run;
- baseline lane: one plain `providers.complete` call per record with the
  engine's oracle prompt, JSON parsed and validated against the domain schema.

Every number written to the results file is measured in this process. The
harness never uses an answer key to score its own lane; the corpus labels are
the ground truth for both lanes.

Run modes (no network is touched unless `--live` is given):
    python -m benchmarks.live_eval --dry-run
    python -m benchmarks.live_eval --validate results.json
    python -m benchmarks.live_eval --summarize results/
    python -m benchmarks.live_eval --live --provider groq|openai|nvidia --model <id> --runs 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from typing import Any

# Work as a file and as a module from any CWD: the root comes from __file__.
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.eval_corpus import domains as corpus
from core import SynapseClient, providers

DOMAINS = tuple(corpus.DOMAINS)
# The default run stays the synthetic corpus; real-world domains are opt-in.
ALL_DOMAINS = DOMAINS + tuple(corpus.REAL_DOMAINS)
REGIMES = ("train", "drift", "holdout")
ORACLE_MAX_TOKENS = 300
ORACLE_TEMPERATURE = 0.0
PROVIDER_ENV = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
LANES = ("synapse", "baseline")


# ---------------------------------------------------------------------------
# Scoring (these definitions define every number reported)
# ---------------------------------------------------------------------------

def _as_mapping(result: Any) -> Mapping | None:
    if result is None:
        return None
    if isinstance(result, Mapping):
        return result
    dump = getattr(result, "model_dump", None)
    if callable(dump):
        return dump()
    return None


def _value_correct(got: Any, want: Any) -> bool:
    # A bool must be a real bool: 1 is not True here.
    if isinstance(want, bool):
        return isinstance(got, bool) and got == want
    if isinstance(want, int):
        return isinstance(got, int) and not isinstance(got, bool) and got == want
    if isinstance(want, float):
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            return False
        return math.isclose(float(got), float(want), rel_tol=1e-6)
    if isinstance(want, str):
        return isinstance(got, str) and got == want
    return got == want


def field_correct(result: Any, expected: Mapping) -> dict[str, bool]:
    """One boolean per expected field; `result=None` marks every field wrong."""
    data = _as_mapping(result)
    out: dict[str, bool] = {}
    for name, want in expected.items():
        if data is None or name not in data:
            out[name] = False
        else:
            out[name] = _value_correct(data[name], want)
    return out


def is_silent_corruption(result: Any, expected: Mapping, schema: type) -> bool:
    """True only for a schema-valid answer with at least one wrong field."""
    data = _as_mapping(result)
    if data is None:
        return False
    try:
        schema(**data)
    except Exception:
        return False
    return not all(field_correct(data, expected).values())


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

def _delta(before: Mapping, after: Mapping, key: str) -> int:
    return int(after.get(key, 0) or 0) - int(before.get(key, 0) or 0)


def _llm_calls(before: Mapping, after: Mapping) -> int:
    return _delta(before, after, "oracle_calls") + _delta(before, after, "synthesis_calls")


def _prompt_tokens(before: Mapping, after: Mapping) -> int:
    return (
        _delta(before, after, "oracle_prompt_tokens")
        + _delta(before, after, "synthesis_prompt_tokens")
    )


def _completion_tokens(before: Mapping, after: Mapping) -> int:
    return (
        _delta(before, after, "oracle_completion_tokens")
        + _delta(before, after, "synthesis_completion_tokens")
    )


def _lane(version_before: int | None, result: Any, before: Mapping, after: Mapping) -> str:
    if result is None:
        return "hard_fail"
    if version_before is None:
        return "cold_start"
    # What actually served the request wins: a failed heal that fell back to the
    # oracle is a fallback, not a heal.
    if _delta(before, after, "fallback_served") > 0:
        return "fallback"
    if _delta(before, after, "heals_triggered") > 0:
        return "heal"
    if _delta(before, after, "audits_unavailable") > 0:
        return "audit_unavailable"
    if _delta(before, after, "shadow_audits_run") > 0:
        return "audit"
    return "fast"


def _stream(records: list[dict], run: int) -> list[dict]:
    """Same order every time for a given run: shuffled train, then drift, holdout."""
    train = [r for r in records if r["regime"] == "train"]
    random.Random(run).shuffle(train)
    drift = [r for r in records if r["regime"] == "drift"]
    holdout = [r for r in records if r["regime"] == "holdout"]
    return train + drift + holdout


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def _write_json(path: str | os.PathLike, payload: dict) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def _baseline_once(
    raw: Any, model: str, prompt: str, schema: type
) -> tuple[dict | None, int, int, str | None]:
    """One per-request baseline: complete -> JSON -> schema validation."""
    completion = providers.complete(
        raw,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=ORACLE_MAX_TOKENS,
        temperature=ORACLE_TEMPERATURE,
        # Identical model settings to SynapseClient's oracle calls; the family
        # decides whether thinking is turned off (Groq, NVIDIA) or left alone.
        reasoning_effort=providers.no_thinking(raw),
    )
    prompt_tokens = int(completion.prompt_tokens or 0)
    completion_tokens = int(completion.completion_tokens or 0)
    try:
        match = re.search(r"\{.*\}", completion.text or "", re.DOTALL)
        if not match:
            raise ValueError("reply contains no JSON object")
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            raise ValueError("reply is not a JSON object")
        deriver = getattr(schema, "derive", None)
        if callable(deriver):
            data = deriver(dict(data))
        schema(**data)
        return data, prompt_tokens, completion_tokens, None
    except Exception as exc:
        return None, prompt_tokens, completion_tokens, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def _telemetry_totals(entries: list[dict]) -> dict:
    """Sum telemetry across finished domain entries (never a partial domain)."""
    totals = {
        "oracle_rejections": 0,
        "heals_triggered": 0,
        "heals_succeeded": 0,
        "synthesis_rejections": {},
    }
    for entry in entries:
        telemetry = entry.get("telemetry") or {}
        for key in ("oracle_rejections", "heals_triggered", "heals_succeeded"):
            totals[key] += int(telemetry.get(key, 0) or 0)
        for reason, count in (telemetry.get("synthesis_rejections") or {}).items():
            totals["synthesis_rejections"][reason] = (
                totals["synthesis_rejections"].get(reason, 0) + int(count or 0)
            )
    return totals


def _build_payload(
    *,
    provider: str,
    model: str,
    runs: int,
    domain_names: tuple[str, ...],
    started: str,
    heal_strategy: str,
    rate_limited_calls: int,
    prices: dict,
    payload_runs: list[dict],
    complete: bool,
    baseline_from: dict | None,
    stopped: str | None = None,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
) -> dict:
    """Recompute aggregates/telemetry totals from every finished domain entry."""
    entries = [
        entry
        for run_entry in payload_runs
        for entry in run_entry["domains"].values()
    ]
    all_rows = [row for entry in entries for row in entry["records"]]
    telemetry_totals = _telemetry_totals(entries)
    pair_count = len(entries)
    pairs_promoted = sum(1 for entry in entries if entry.get("cold_start_ok"))
    aggregates = _aggregate(all_rows, pair_count, pairs_promoted, telemetry_totals)
    # Honest only when every row was measured with the wait split out; a reused
    # or resumed row from an older file has no wait_ms.
    latency_excludes_waits = all(
        "wait_ms" in row[lane] for row in all_rows for lane in LANES
    )
    meta = {
        "provider": provider,
        "model": model,
        "runs": runs,
        "domains": list(domain_names),
        "corpus_seed": corpus.SEED,
        "started_utc": started,
        "finished_utc": _utc_now(),
        "git_sha": _git_sha(),
        "heal_strategy": heal_strategy,
        "rate_limited_calls": rate_limited_calls,
        "prices": prices,
        "complete": complete,
        "baseline_from": baseline_from,
        "latency_excludes_waits": latency_excludes_waits,
        # Both are None unless a synthesis split was asked for; older
        # files simply lack the keys and still validate.
        "synthesis_provider": synthesis_provider,
        "synthesis_model": synthesis_model,
    }
    if stopped is not None:
        meta["stopped"] = stopped
    return {"meta": meta, "runs": payload_runs, "aggregates": aggregates}


def _load_baseline(
    path: str | os.PathLike,
    provider: str,
    model: str,
    domain_names: tuple[str, ...],
) -> tuple[dict, dict]:
    """Load a previous run's baseline lane, keyed by (domain, record idx)."""
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    meta = doc.get("meta") or {}
    if meta.get("provider") != provider or meta.get("model") != model:
        raise ValueError(
            f"baseline_from {path}: provider/model do not match this run"
        )
    if meta.get("corpus_seed") != corpus.SEED:
        raise ValueError(
            f"baseline_from {path}: corpus seed {meta.get('corpus_seed')!r} "
            f"does not match {corpus.SEED!r}"
        )
    index: dict[tuple[str, Any], dict] = {}
    seen_domains: set[str] = set()
    for run_entry in doc.get("runs") or []:
        for domain, entry in (run_entry.get("domains") or {}).items():
            seen_domains.add(domain)
            for row in entry.get("records") or []:
                index.setdefault((domain, row["idx"]), row.get("baseline"))
    for domain in domain_names:
        if domain not in seen_domains:
            raise ValueError(
                f"baseline_from {path}: no baseline rows for domain {domain!r}"
            )
        for rec in corpus.load(domain):
            key = (domain, rec["idx"])
            if index.get(key) is None:
                raise ValueError(
                    f"baseline_from {path}: missing baseline for "
                    f"domain {domain!r} record {rec['idx']}"
                )
    label = {
        "file": os.path.basename(str(path)),
        "git_sha": meta.get("git_sha"),
        "finished_utc": meta.get("finished_utc"),
    }
    return index, label


def _check_resume_config(
    doc: Mapping,
    *,
    provider: str,
    model: str,
    runs: int,
    domain_names: tuple[str, ...],
    baseline_label: dict | None,
    heal_strategy: str,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
) -> None:
    meta = doc.get("meta") or {}
    prior_baseline = meta.get("baseline_from")
    prior_file = (
        prior_baseline.get("file") if isinstance(prior_baseline, Mapping) else None
    )
    current_file = baseline_label.get("file") if baseline_label else None
    checks = (
        ("provider", meta.get("provider"), provider),
        ("model", meta.get("model"), model),
        ("runs", meta.get("runs"), runs),
        ("domains", list(meta.get("domains") or []), list(domain_names)),
        ("corpus_seed", meta.get("corpus_seed"), corpus.SEED),
        ("heal_strategy", meta.get("heal_strategy"), heal_strategy),
        ("baseline_from", prior_file, current_file),
        ("synthesis_provider", meta.get("synthesis_provider"), synthesis_provider),
        ("synthesis_model", meta.get("synthesis_model"), synthesis_model),
    )
    for name, got, want in checks:
        if got != want:
            raise ValueError(
                f"resume: {name} differs from the existing file "
                f"({got!r} != {want!r})"
            )


def _stream_domain(
    make_client: Callable[[], Any],
    *,
    model: str,
    run: int,
    domain: str,
    heal_strategy: str,
    baseline_index: dict | None,
    stop_on_rate_limit: bool,
    synthesis_client: Any = None,
    synthesis_model: str | None = None,
) -> tuple[dict | None, str | None]:
    """Stream one (run, domain) through both lanes and return its entry."""
    schema = corpus.SCHEMAS[domain]
    task_description = corpus.TASK_DESCRIPTIONS[domain]
    records = _stream(corpus.load(domain), run)
    raw = make_client()
    rate_limits_at_start = providers.rate_limit_failures()

    engine_kwargs: dict[str, Any] = {"heal_strategy": heal_strategy}
    if synthesis_client is not None:
        engine_kwargs["synthesis_client"] = synthesis_client
        engine_kwargs["synthesis_model_id"] = synthesis_model

    with tempfile.TemporaryDirectory(
        prefix=f"synapse_live_eval_{run}_{domain}_"
    ) as root:
        client = SynapseClient(
            raw, root=root, model_id=model,
            engine_kwargs=engine_kwargs,
        )
        domain_rows: list[dict] = []
        stopped = False
        try:
            engine = None
            for rec in records:
                version_before = (
                    engine.live_version() if engine is not None else None
                )
                before = engine.telemetry_.summary() if engine is not None else {}

                wait_before = providers.waited_seconds()
                syn_t0 = time.perf_counter()
                result = None
                error = None
                try:
                    response = client.chat.completions.parse(
                        model=model,
                        messages=[
                            {"role": "system", "content": task_description},
                            {"role": "user", "content": rec["text"]},
                        ],
                        response_format=schema,
                        synapse_task=domain,
                    )
                    result = response.choices[0].message.parsed.model_dump()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                syn_latency_ms = (time.perf_counter() - syn_t0) * 1000
                syn_wait_ms = (
                    providers.waited_seconds() - wait_before
                ) * 1000

                engine = client._engines.get(domain)
                after = engine.telemetry_.summary() if engine is not None else {}
                synapse = {
                    "lane": _lane(version_before, result, before, after),
                    "result": result,
                    "error": error,
                    "field_correct": field_correct(result, rec["expected"]),
                    "llm_calls": _llm_calls(before, after),
                    "prompt_tokens": _prompt_tokens(before, after),
                    "completion_tokens": _completion_tokens(before, after),
                    # Latency is work, not the time our own pacing/backoff
                    # asked the process to sleep.
                    "latency_ms": round(
                        max(0.0, syn_latency_ms - syn_wait_ms), 3
                    ),
                    "wait_ms": round(syn_wait_ms, 3),
                }

                if baseline_index is not None:
                    # The lane was measured earlier on the same model/corpus;
                    # copying it is honest only with the reused label.
                    baseline = {
                        **(baseline_index[(domain, rec["idx"])] or {}),
                        "reused": True,
                    }
                else:
                    # The baseline uses the engine's own oracle prompt, so the
                    # only difference between lanes is the SYNAPSE machinery.
                    if engine is None:
                        engine = client._engine_for(
                            schema, domain, task_description
                        )
                    prompt = engine.build_oracle_prompt(rec["text"])
                    base_wait_before = providers.waited_seconds()
                    base_t0 = time.perf_counter()
                    base_result = None
                    base_error = None
                    base_prompt_tokens = 0
                    base_completion_tokens = 0
                    try:
                        (
                            base_result,
                            base_prompt_tokens,
                            base_completion_tokens,
                            base_error,
                        ) = _baseline_once(raw, model, prompt, schema)
                    except Exception as exc:
                        base_error = f"{type(exc).__name__}: {exc}"
                    base_latency_ms = (time.perf_counter() - base_t0) * 1000
                    base_wait_ms = (
                        providers.waited_seconds() - base_wait_before
                    ) * 1000
                    baseline = {
                        "lane": "per_request",
                        "result": base_result,
                        "error": base_error,
                        "field_correct": field_correct(
                            base_result, rec["expected"]
                        ),
                        "llm_calls": 1,
                        "prompt_tokens": base_prompt_tokens,
                        "completion_tokens": base_completion_tokens,
                        "latency_ms": round(
                            max(0.0, base_latency_ms - base_wait_ms), 3
                        ),
                        "wait_ms": round(base_wait_ms, 3),
                    }

                row = {
                    "idx": rec["idx"],
                    "regime": rec["regime"],
                    "format": rec["format"],
                    "expected": rec["expected"],
                    "synapse": synapse,
                    "baseline": baseline,
                }
                domain_rows.append(row)
                if (
                    stop_on_rate_limit
                    and providers.rate_limit_failures() > rate_limits_at_start
                ):
                    stopped = True
                    break
        finally:
            for eng in client._engines.values():
                eng.close()

        if stopped:
            # The interrupted domain is discarded, never half-recorded.
            return None, f"{domain} (run {run}) hit an exhausted rate limit"

        telemetry = engine.telemetry_.summary() if engine is not None else {}
        promoted = bool(engine is not None and engine.live_version() is not None)
        return {
            "records": domain_rows,
            "telemetry": telemetry,
            "cold_start_ok": promoted,
        }, None


def run_eval(
    make_client: Callable[[], Any],
    *,
    provider: str,
    model: str,
    runs: int,
    out_path: str | os.PathLike,
    domains: list[str] | tuple[str, ...] | None = None,
    usd_per_1k_prompt: float | None = None,
    usd_per_1k_completion: float | None = None,
    heal_strategy: str = "portfolio",
    resume: bool = False,
    baseline_from: str | os.PathLike | None = None,
    stop_on_rate_limit: bool = False,
    synthesis_make_client: Callable[[], Any] | None = None,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
) -> dict:
    """Stream the corpus through both lanes, checkpointing every domain."""
    split = (synthesis_make_client, synthesis_provider, synthesis_model)
    if any(part is not None for part in split) and not all(
        part is not None for part in split
    ):
        raise ValueError(
            "synthesis split needs all of synthesis_make_client, "
            "synthesis_provider and synthesis_model"
        )
    domain_names = tuple(domains) if domains else DOMAINS
    unknown = [domain for domain in domain_names if domain not in ALL_DOMAINS]
    if unknown:
        raise ValueError(f"unknown domain(s): {', '.join(unknown)}")

    baseline_index = None
    baseline_label = None
    if baseline_from is not None:
        baseline_index, baseline_label = _load_baseline(
            baseline_from, provider, model, domain_names
        )

    resume_doc = None
    if resume and pathlib.Path(out_path).exists():
        resume_doc = json.loads(
            pathlib.Path(out_path).read_text(encoding="utf-8")
        )
        _check_resume_config(
            resume_doc,
            provider=provider,
            model=model,
            runs=runs,
            domain_names=domain_names,
            baseline_label=baseline_label,
            heal_strategy=heal_strategy,
            synthesis_provider=synthesis_provider,
            synthesis_model=synthesis_model,
        )

    if resume_doc is not None:
        prior_meta = resume_doc.get("meta") or {}
        started = prior_meta.get("started_utc") or _utc_now()
        rate_limited_total = int(prior_meta.get("rate_limited_calls", 0) or 0)
        run_entries: dict[int, dict] = {}
        for entry in resume_doc.get("runs") or []:
            index = int(entry["run"])
            run_entries[index] = {
                "run": index,
                "domains": dict(entry.get("domains") or {}),
            }
    else:
        started = _utc_now()
        rate_limited_total = 0
        run_entries = {}

    prices = {
        "usd_per_1k_prompt": usd_per_1k_prompt,
        "usd_per_1k_completion": usd_per_1k_completion,
    }

    def ordered_runs() -> list[dict]:
        return [
            run_entries[index]
            for index in sorted(run_entries)
            if run_entries[index]["domains"]
        ]

    def checkpoint(
        complete: bool, stopped: str | None = None
    ) -> dict:
        payload = _build_payload(
            provider=provider,
            model=model,
            runs=runs,
            domain_names=domain_names,
            started=started,
            heal_strategy=heal_strategy,
            rate_limited_calls=rate_limited_total,
            prices=prices,
            payload_runs=ordered_runs(),
            complete=complete,
            baseline_from=baseline_label,
            stopped=stopped,
            synthesis_provider=synthesis_provider,
            synthesis_model=synthesis_model,
        )
        _write_json(out_path, payload)
        return payload

    for run in range(runs):
        run_entry = run_entries.setdefault(run, {"run": run, "domains": {}})
        for domain in domain_names:
            if domain in run_entry["domains"]:
                continue  # finished in an earlier session; never re-run
            before = providers.rate_limit_failures()
            domain_entry, stopped_reason = _stream_domain(
                make_client,
                model=model,
                run=run,
                domain=domain,
                heal_strategy=heal_strategy,
                baseline_index=baseline_index,
                stop_on_rate_limit=stop_on_rate_limit,
                synthesis_client=(
                    synthesis_make_client()
                    if synthesis_make_client is not None
                    else None
                ),
                synthesis_model=synthesis_model,
            )
            if stopped_reason is not None:
                # The interrupted domain's calls never enter the results.
                return checkpoint(complete=False, stopped=stopped_reason)
            run_entry["domains"][domain] = domain_entry
            rate_limited_total += (
                providers.rate_limit_failures() - before
            )
            checkpoint(complete=False)

    return checkpoint(complete=True)


def _aggregate(
    rows: list[dict], pair_count: int, pairs_promoted: int, telemetry_totals: Mapping
) -> dict:
    total = len(rows)
    out: dict = {}
    for lane_name in LANES:
        per_regime = {regime: [0, 0] for regime in REGIMES}
        correct_all = 0
        corruptions = 0
        hard_failures = 0
        llm_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        latencies: list[float] = []
        for row in rows:
            lane = row[lane_name]
            ok = all(lane["field_correct"].values())
            bucket = per_regime[row["regime"]]
            bucket[0] += int(ok)
            bucket[1] += 1
            correct_all += int(ok)
            hard_failures += int(lane["result"] is None)
            llm_calls += int(lane["llm_calls"])
            prompt_tokens += int(lane["prompt_tokens"])
            completion_tokens += int(lane["completion_tokens"])
            latencies.append(float(lane["latency_ms"]))
            corruptions += int(
                is_silent_corruption(lane["result"], row["expected"], _schema_for(row))
            )

        accuracy = {
            regime: round(per_regime[regime][0] / per_regime[regime][1], 6)
            if per_regime[regime][1]
            else 0.0
            for regime in REGIMES
        }
        accuracy["all"] = round(correct_all / total, 6) if total else 0.0
        lane_out = {
            "field_accuracy": accuracy,
            "silent_corruptions": corruptions,
            "hard_failures": hard_failures,
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms_p50": round(statistics.median(latencies), 3) if latencies else 0.0,
        }
        if lane_name == "synapse":
            lane_out["zero_llm_share"] = (
                round(sum(1 for row in rows if row["synapse"]["llm_calls"] == 0) / total, 6)
                if total
                else 0.0
            )
            lane_out["oracle_rejections"] = int(
                telemetry_totals.get("oracle_rejections", 0)
            )
            lane_out["heals_triggered"] = int(
                telemetry_totals.get("heals_triggered", 0)
            )
            lane_out["heals_succeeded"] = int(
                telemetry_totals.get("heals_succeeded", 0)
            )
            lane_out["synthesis_rejections"] = dict(
                telemetry_totals.get("synthesis_rejections", {}) or {}
            )
            lane_out["cold_start_ok"] = (
                round(pairs_promoted / pair_count, 6) if pair_count else 0.0
            )
        out[lane_name] = lane_out
    return out


def _schema_for(row: dict) -> type:
    # Records carry no domain name; the schema is recovered from the fields.
    # Every corpus schema has a distinct field set, so this is unambiguous.
    key = frozenset(row["expected"])
    for schema in corpus.SCHEMAS.values():
        if frozenset(schema.model_fields) == key:
            return schema
    raise KeyError(f"no corpus schema matches fields {sorted(key)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _dry_run() -> int:
    total = 0
    problems = 0
    for domain in DOMAINS:
        records = corpus.load(domain)
        bad = [(rec.get("idx"), msg) for rec in records for msg in corpus.check_record(domain, rec)]
        suffix = "" if not bad else f" -- {len(bad)} problem(s)"
        print(f"{domain}: {len(records)} records{suffix}")
        for idx, msg in bad[:10]:
            print(f"  record {idx}: {msg}")
        total += len(records)
        problems += len(bad)
    print(f"total: {total} records")
    # Real-world domains are opt-in, so they are checked after the synthetic
    # total and labelled; the default run's output is unchanged.
    for domain in corpus.REAL_DOMAINS:
        records = corpus.load(domain)
        bad = [(rec.get("idx"), msg) for rec in records for msg in corpus.check_record(domain, rec)]
        suffix = "" if not bad else f" -- {len(bad)} problem(s)"
        print(f"{domain}: {len(records)} records (real-world){suffix}")
        for idx, msg in bad[:10]:
            print(f"  record {idx}: {msg}")
        problems += len(bad)
    return 1 if problems else 0


def _validate_doc(doc: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(doc, Mapping):
        return ["top level is not a JSON object"]

    def need(obj: Any, key: str, where: str) -> Any:
        if not isinstance(obj, Mapping) or key not in obj:
            problems.append(f"{where}: missing {key!r}")
            return None
        return obj[key]

    meta = need(doc, "meta", "top")
    for key in (
        "provider",
        "model",
        "runs",
        "domains",
        "corpus_seed",
        "started_utc",
        "finished_utc",
        "git_sha",
        "rate_limited_calls",
        "prices",
    ):
        need(meta, key, "meta")

    if isinstance(meta, Mapping) and "rate_limited_calls" in meta:
        limited = meta["rate_limited_calls"]
        if not isinstance(limited, int) or isinstance(limited, bool):
            problems.append("meta.rate_limited_calls: must be an integer")
        elif limited > 0:
            problems.append(
                f"meta.rate_limited_calls: {limited} exhausted rate limit(s); "
                "this run is not clean"
            )

    # An incomplete checkpoint is a problem; older files have no `complete` key.
    if isinstance(meta, Mapping) and "complete" in meta:
        complete = meta["complete"]
        if complete is False:
            problems.append("meta.complete: false -- this run is incomplete")
        elif complete is not True:
            problems.append("meta.complete: must be a boolean")

    runs = need(doc, "runs", "top")
    if isinstance(runs, list):
        if isinstance(meta, Mapping) and isinstance(meta.get("runs"), int):
            if len(runs) != meta["runs"]:
                problems.append(
                    f"runs: {len(runs)} entries but meta.runs is {meta['runs']}"
                )
        for ri, run in enumerate(runs):
            need(run, "run", f"runs[{ri}]")
            domains = need(run, "domains", f"runs[{ri}]")
            if not isinstance(domains, Mapping):
                continue
            for domain, entry in domains.items():
                where = f"runs[{ri}].domains[{domain}]"
                for key in ("records", "telemetry", "cold_start_ok"):
                    need(entry, key, where)
                records = entry.get("records") if isinstance(entry, Mapping) else None
                if not isinstance(records, list):
                    problems.append(f"{where}.records: not a list")
                    continue
                for rec in records:
                    for key in ("idx", "regime", "format", "expected", "synapse", "baseline"):
                        need(rec, key, f"{where}.records")
                    for lane_name in LANES:
                        lane = rec.get(lane_name) if isinstance(rec, Mapping) else None
                        for key in (
                            "lane",
                            "field_correct",
                            "llm_calls",
                            "prompt_tokens",
                            "completion_tokens",
                            "latency_ms",
                        ):
                            need(lane, key, f"{where}.records.{lane_name}")

    aggregates = need(doc, "aggregates", "top")
    for lane_name in LANES:
        lane = need(aggregates, lane_name, "aggregates")
        for key in (
            "field_accuracy",
            "silent_corruptions",
            "hard_failures",
            "llm_calls",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms_p50",
        ):
            need(lane, key, f"aggregates.{lane_name}")
        accuracy = lane.get("field_accuracy") if isinstance(lane, Mapping) else None
        for regime in (*REGIMES, "all"):
            need(accuracy, regime, f"aggregates.{lane_name}.field_accuracy")
    synapse = aggregates.get("synapse") if isinstance(aggregates, Mapping) else None
    for key in (
        "zero_llm_share",
        "oracle_rejections",
        "heals_triggered",
        "heals_succeeded",
        "cold_start_ok",
    ):
        need(synapse, key, "aggregates.synapse")
    return problems


def _validate_file(path: str) -> int:
    try:
        doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"{path}: cannot read JSON: {exc}")
        return 1
    problems = _validate_doc(doc)
    if problems:
        for problem in problems:
            print(problem)
        return 1
    print(f"{path}: ok")
    return 0


def _summary_lines(doc: Mapping, source: str) -> list[str]:
    meta = doc["meta"]
    lines = [
        f"== {source} ==",
        f"provider: {meta['provider']}  model: {meta['model']}  runs: {meta['runs']}",
    ]
    for lane_name in LANES:
        lane = doc["aggregates"][lane_name]
        acc = lane["field_accuracy"]
        lines.append(
            f"  {lane_name}: acc train={acc['train']:.3f} drift={acc['drift']:.3f} "
            f"holdout={acc['holdout']:.3f} all={acc['all']:.3f} | "
            f"silent={lane['silent_corruptions']} hard={lane['hard_failures']} "
            f"calls={lane['llm_calls']} "
            f"tokens={lane['prompt_tokens']}+{lane['completion_tokens']} "
            f"p50={lane['latency_ms_p50']:.3f}ms"
        )
    syn = doc["aggregates"]["synapse"]
    lines.append(
        f"  synapse extras: zero_llm_share={syn['zero_llm_share']:.3f} "
        f"oracle_rejections={syn['oracle_rejections']} "
        f"heals={syn['heals_triggered']}/{syn['heals_succeeded']} "
        f"cold_start_ok={syn['cold_start_ok']:.3f}"
    )
    limited = int(meta.get("rate_limited_calls", 0) or 0)
    if limited > 0:
        lines.append(
            f"  NOT CLEAN: {limited} exhausted rate limit(s) -- do not cite this run"
        )
    baseline_from = meta.get("baseline_from")
    if isinstance(baseline_from, Mapping) and baseline_from.get("file"):
        lines.append(
            f"  baseline lane reused from {baseline_from['file']} "
            f"(git_sha={baseline_from.get('git_sha')})"
        )
    rejections = syn.get("synthesis_rejections") or {}
    if rejections:
        ordered = sorted(rejections.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append(
            "  synthesis rejections: "
            + " ".join(f"{reason}={count}" for reason, count in ordered)
        )
    return lines


def _summarize_dir(path: str) -> int:
    folder = pathlib.Path(path)
    if not folder.is_dir():
        print(f"{path}: not a directory")
        return 1
    valid = 0
    for file in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skip {file}: cannot read JSON: {exc}")
            continue
        problems = _validate_doc(doc)
        if problems:
            print(f"skip {file}: {problems[0]}")
            continue
        valid += 1
        print("\n".join(_summary_lines(doc, str(file))))
    if not valid:
        print(f"{path}: no valid results files")
        return 1
    return 0


def _live_make_client(provider: str) -> Callable[[], Any]:
    if provider == "groq":
        from groq import Groq

        key = os.environ["GROQ_API_KEY"]
        return lambda: Groq(api_key=key)
    from openai import OpenAI

    if provider == "nvidia":
        key = os.environ["NVIDIA_API_KEY"]
        # NVIDIA's free endpoints allow ~40 requests/minute; pace just under
        # that unless the user chose their own interval.
        os.environ.setdefault("SYNAPSE_MIN_INTERVAL_S", "1.6")
        return lambda: OpenAI(base_url=NVIDIA_BASE_URL, api_key=key)
    key = os.environ["OPENAI_API_KEY"]
    return lambda: OpenAI(api_key=key)


def _live(args: argparse.Namespace) -> int:
    if not args.provider or not args.model:
        print("--live needs --provider and --model", file=sys.stderr)
        return 2

    domain_names = None
    if args.domains:
        domain_names = tuple(
            part.strip() for part in args.domains.split(",") if part.strip()
        )
        unknown = [domain for domain in domain_names if domain not in ALL_DOMAINS]
        if unknown or not domain_names:
            shown = ", ".join(unknown) if unknown else args.domains
            print(f"unknown domain(s): {shown}", file=sys.stderr)
            return 2

    env_var = PROVIDER_ENV[args.provider]
    # NVIDIA uses the OpenAI SDK; its extra is `openai`, not `nvidia`.
    extra = "openai" if args.provider == "nvidia" else args.provider
    if not os.environ.get(env_var):
        print(f"{env_var} is not set. Export it: export {env_var}=<key>", file=sys.stderr)
        print(f"If the SDK is missing: pip install 'synapse-core[{extra}]'", file=sys.stderr)
        return 2
    try:
        make_client = _live_make_client(args.provider)
    except ImportError as exc:
        print(f"provider SDK not installed: {exc}", file=sys.stderr)
        print(f"pip install 'synapse-core[{extra}]'", file=sys.stderr)
        return 2

    synthesis_make_client = None
    if (args.synthesis_provider is None) != (args.synthesis_model is None):
        print("--synthesis-provider and --synthesis-model must be given together",
              file=sys.stderr)
        return 2
    if args.synthesis_provider is not None:
        synth_env = PROVIDER_ENV[args.synthesis_provider]
        synth_extra = (
            "openai" if args.synthesis_provider == "nvidia"
            else args.synthesis_provider
        )
        if not os.environ.get(synth_env):
            print(f"{synth_env} is not set. Export it: export {synth_env}=<key>",
                  file=sys.stderr)
            print(f"If the SDK is missing: pip install 'synapse-core[{synth_extra}]'",
                  file=sys.stderr)
            return 2
        try:
            synthesis_make_client = _live_make_client(args.synthesis_provider)
        except ImportError as exc:
            print(f"synthesis provider SDK not installed: {exc}", file=sys.stderr)
            print(f"pip install 'synapse-core[{synth_extra}]'", file=sys.stderr)
            return 2

    if args.resume:
        # The flagged file is both the checkpoint to continue and the output.
        out_path = pathlib.Path(args.resume)
        resume = True
    else:
        date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        safe_model = args.model.replace("/", "-")
        stem = f"live_eval_{args.provider}_{safe_model}"
        if args.synthesis_model:
            stem += f"_synth-{args.synthesis_model.replace('/', '-')}"
        out_path = ROOT / "results" / (
            f"{stem}_{args.heal_strategy}_{date}.json"
        )
        resume = False

    try:
        result = run_eval(
            make_client,
            provider=args.provider,
            model=args.model,
            runs=args.runs,
            out_path=str(out_path),
            domains=domain_names,
            heal_strategy=args.heal_strategy,
            resume=resume,
            baseline_from=args.baseline_from,
            stop_on_rate_limit=True,
            synthesis_make_client=synthesis_make_client,
            synthesis_provider=args.synthesis_provider,
            synthesis_model=args.synthesis_model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not (result.get("meta") or {}).get("complete", True):
        stopped = (result.get("meta") or {}).get("stopped") or "run did not complete"
        print(f"stopped: {stopped}", file=sys.stderr)
        print(f"resume with: --resume {out_path}", file=sys.stderr)
        return 3

    print(f"wrote {out_path}")
    print("\n".join(_summary_lines(result, str(out_path))))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.live_eval",
        description="SYNAPSE-0 live evaluation harness",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate the corpus offline")
    mode.add_argument("--validate", metavar="FILE", help="check a results file")
    mode.add_argument("--summarize", metavar="DIR", help="print every valid results file")
    mode.add_argument("--live", action="store_true", help="run against a real provider")
    parser.add_argument("--provider", choices=("groq", "openai", "nvidia"))
    parser.add_argument("--model")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--heal-strategy", choices=("portfolio", "rewrite"),
                        default="portfolio")
    parser.add_argument("--domains", metavar="a,b",
                        help="comma-separated subset of corpus domains")
    parser.add_argument("--resume", metavar="FILE",
                        help="continue the interrupted results file FILE")
    parser.add_argument("--baseline-from", metavar="FILE",
                        help="reuse the baseline lane measured in FILE")
    parser.add_argument("--synthesis-provider", choices=("groq", "openai", "nvidia"),
                        help="provider that writes the parsers (split run)")
    parser.add_argument("--synthesis-model",
                        help="model that writes the parsers (split run)")
    args = parser.parse_args(argv)

    if args.dry_run:
        return _dry_run()
    if args.validate:
        return _validate_file(args.validate)
    if args.summarize:
        return _summarize_dir(args.summarize)
    if args.live:
        return _live(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
