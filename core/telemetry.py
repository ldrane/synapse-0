"""SYNAPSE-0 telemetry: in-memory ROI accounting + operational metrics.

Honest ledger: a request is a fast_path_hit only when resolved with zero LLM
calls (not shadow-sampled, no heal). A matched shadow audit spent one oracle
call — the same cost as the traditional flow — so it contributes zero
savings. Heal costs are tracked operationally but not netted against savings.
"""
import json
import os

REJECTION_REASONS = {
    "truncated",
    "empty",
    "G0_ast",
    "G1_timeout",
    "G1_runtime",
    "G1_schema",
    "G1_occurrence",
    "G1_ground_truth",
    "G2_start",
    "G2_regression",
    "other",
}
SYNTHESIS_PHASES = {"cold_start", "heal"}


class Telemetry:
    def __init__(self, *, usd_per_1k_prompt: float | None = None,
                 usd_per_1k_completion: float | None = None):
        self.usd_per_1k_prompt = usd_per_1k_prompt
        self.usd_per_1k_completion = usd_per_1k_completion
        self.total_requests = 0
        self.fast_path_hits = 0
        self.shadow_audits_run = 0
        self.audits_unavailable = 0
        self.divergences_detected = 0
        self.quarantines = 0
        self.fallback_served = 0
        self.hard_failures = 0
        self.oracle_rejections = 0
        self.heals_triggered = 0
        self.heals_succeeded = 0
        self.oracle_calls = 0
        self.oracle_prompt_tokens = 0
        self.oracle_completion_tokens = 0
        self.synthesis_calls = 0
        self.synthesis_prompt_tokens = 0
        self.synthesis_completion_tokens = 0
        # Why candidates were rejected (reason -> count) plus the most recent
        # details, capped so a long heal loop cannot grow the results file.
        self.synthesis_rejections: dict[str, int] = {}
        self.synthesis_rejection_samples: list[dict] = []
        # Portfolio mode: parts/routes are set by the engine; the counters are
        # incremented where the event happens.
        self.portfolio_parts = 0
        self.portfolio_routes = 0
        self.probe_binds = 0
        self.llm_only_served = 0
        self.layouts_given_up = 0
        self._fast_latency_sum = 0.0
        self._llm_latency_sum = 0.0

    # -- recording -----------------------------------------------------------

    def record_request(self) -> None:
        self.total_requests += 1

    def record_fast_path(self, latency_ms: float) -> None:
        self.fast_path_hits += 1
        self._fast_latency_sum += latency_ms

    def record_shadow_audit(self, llm_latency_ms: float) -> None:
        self.shadow_audits_run += 1
        self._llm_latency_sum += llm_latency_ms

    def record_audit_unavailable(self) -> None:
        """The audit's oracle call failed or answered invalidly: fail-open, but
        this request is not clean evidence."""
        self.audits_unavailable += 1

    def record_divergence(self) -> None:
        self.divergences_detected += 1

    def record_quarantine(self) -> None:
        self.quarantines += 1

    def record_fallback(self) -> None:
        """Fail-safe routing: this request was served by the oracle (zero savings)."""
        self.fallback_served += 1

    def record_hard_failure(self) -> None:
        """Honest total failure: heal failed and the oracle was invalid.
        The request produced NO result (SynapseFallbackError raised)."""
        self.hard_failures += 1

    def record_oracle_rejection(self) -> None:
        """The oracle's answer failed the provenance (occurrence) contract:
        useless as truth in a heal/fallback, ignored as audit evidence."""
        self.oracle_rejections += 1

    def record_llm_usage(self, kind: str, prompt_tokens: int,
                         completion_tokens: int) -> None:
        """Record one provider call's real token usage, by call kind
        ('oracle' = truth/audit, 'synthesis' = code synthesis/heal)."""
        if kind == "oracle":
            self.oracle_calls += 1
            self.oracle_prompt_tokens += prompt_tokens
            self.oracle_completion_tokens += completion_tokens
        elif kind == "synthesis":
            self.synthesis_calls += 1
            self.synthesis_prompt_tokens += prompt_tokens
            self.synthesis_completion_tokens += completion_tokens
        else:
            raise ValueError(
                f"unknown usage kind: {kind!r} (expected 'oracle' or 'synthesis')"
            )

    def record_heal(self, succeeded: bool) -> None:
        self.heals_triggered += 1
        if succeeded:
            self.heals_succeeded += 1

    def record_synthesis_rejection(self, phase: str, reason: str, detail: str,
                                   completion_tokens: int = 0) -> None:
        """One rejected parser candidate, with the phase that produced it and
        why the gate or the token budget rejected it."""
        if phase not in SYNTHESIS_PHASES:
            raise ValueError(
                f"unknown synthesis phase: {phase!r} (expected one of {sorted(SYNTHESIS_PHASES)})"
            )
        if reason not in REJECTION_REASONS:
            raise ValueError(
                f"unknown rejection reason: {reason!r} (expected one of {sorted(REJECTION_REASONS)})"
            )
        self.synthesis_rejections[reason] = self.synthesis_rejections.get(reason, 0) + 1
        self.synthesis_rejection_samples.append(
            {
                "phase": phase,
                "reason": reason,
                "detail": str(detail)[:300],
                "completion_tokens": completion_tokens,
            }
        )
        # Keep only the most recent 20; the counters keep the full totals.
        del self.synthesis_rejection_samples[:-20]

    def reset(self) -> None:
        self.__init__(
            usd_per_1k_prompt=self.usd_per_1k_prompt,
            usd_per_1k_completion=self.usd_per_1k_completion,
        )

    # -- reporting -----------------------------------------------------------

    @property
    def fast_path_latency_ms_avg(self) -> float:
        return self._fast_latency_sum / self.fast_path_hits if self.fast_path_hits else 0.0

    @property
    def llm_latency_ms_avg(self) -> float:
        return self._llm_latency_sum / self.shadow_audits_run if self.shadow_audits_run else 0.0

    def fast_path_snapshot(self) -> tuple[int, int]:
        """(fast_path_hits, estimated_tokens_saved), with the same formula and
        rounding as summary(), for per-request deltas without the full dict."""
        if self.oracle_calls:
            mean_prompt = self.oracle_prompt_tokens / self.oracle_calls
            mean_completion = self.oracle_completion_tokens / self.oracle_calls
        else:
            mean_prompt = mean_completion = 0.0
        mean_oracle_tokens = mean_prompt + mean_completion
        return (
            self.fast_path_hits,
            round(self.fast_path_hits * mean_oracle_tokens),
        )

    def summary(self) -> dict:
        ratio = (self.fast_path_hits / self.total_requests) if self.total_requests else 0.0
        if self.oracle_calls:
            mean_prompt = self.oracle_prompt_tokens / self.oracle_calls
            mean_completion = self.oracle_completion_tokens / self.oracle_calls
        else:
            mean_prompt = mean_completion = 0.0
        mean_oracle_tokens = mean_prompt + mean_completion
        if self.usd_per_1k_prompt is not None and self.usd_per_1k_completion is not None:
            usd_saved = round(self.fast_path_hits * (
                mean_prompt / 1000 * self.usd_per_1k_prompt
                + mean_completion / 1000 * self.usd_per_1k_completion
            ), 6)
        else:
            usd_saved = None
        return {
            "total_requests": self.total_requests,
            "fast_path_hits": self.fast_path_hits,
            "shadow_audits_run": self.shadow_audits_run,
            "audits_unavailable": self.audits_unavailable,
            "divergences_detected": self.divergences_detected,
            "quarantines": self.quarantines,
            "fallback_served": self.fallback_served,
            "hard_failures": self.hard_failures,
            "oracle_rejections": self.oracle_rejections,
            "heals_triggered": self.heals_triggered,
            "heals_succeeded": self.heals_succeeded,
            "oracle_calls": self.oracle_calls,
            "oracle_prompt_tokens": self.oracle_prompt_tokens,
            "oracle_completion_tokens": self.oracle_completion_tokens,
            "synthesis_calls": self.synthesis_calls,
            "synthesis_prompt_tokens": self.synthesis_prompt_tokens,
            "synthesis_completion_tokens": self.synthesis_completion_tokens,
            "synthesis_rejections": dict(self.synthesis_rejections),
            "synthesis_rejection_samples": [dict(s) for s in self.synthesis_rejection_samples],
            "portfolio_parts": self.portfolio_parts,
            "portfolio_routes": self.portfolio_routes,
            "probe_binds": self.probe_binds,
            "llm_only_served": self.llm_only_served,
            "layouts_given_up": self.layouts_given_up,
            "fast_path_latency_ms_avg": round(self.fast_path_latency_ms_avg, 4),
            "llm_latency_ms_avg": round(self.llm_latency_ms_avg, 2),
            "sampling_savings_ratio": round(ratio, 4),
            "mean_oracle_tokens": round(mean_oracle_tokens, 4),
            "estimated_tokens_saved": round(self.fast_path_hits * mean_oracle_tokens),
            "investment_tokens": self.synthesis_prompt_tokens + self.synthesis_completion_tokens,
            "estimated_usd_saved": usd_saved,
        }

    def table(self) -> str:
        s = self.summary()
        usd = s["estimated_usd_saved"]
        usd_text = "n/a" if usd is None else f"${usd:.6f}"
        lines = [
            "=== SYNAPSE-0 TELEMETRY ===",
            f"total_requests          {s['total_requests']:>12}",
            f"fast_path_hits          {s['fast_path_hits']:>12}  ({s['sampling_savings_ratio']:.1%} zero-LLM)",
            f"shadow_audits_run       {s['shadow_audits_run']:>12}",
            f"divergences_detected    {s['divergences_detected']:>12}",
            f"quarantines             {s['quarantines']:>12}",
            f"fallbacks_served        {s['fallback_served']:>12}",
            f"hard_failures           {s['hard_failures']:>12}",
            f"heals ok/triggered      {s['heals_succeeded']:>4}/{s['heals_triggered']:<7}",
            f"fast_path_latency_avg   {s['fast_path_latency_ms_avg']:>10.4f} ms",
            f"llm_oracle_latency_avg  {s['llm_latency_ms_avg']:>10.2f} ms",
            f"estimated_tokens_saved  {s['estimated_tokens_saved']:>12}",
            f"estimated_usd_saved     {usd_text:>12}",
        ]
        return "\n".join(lines)

    def dump(self, path: str) -> None:
        """Atomic persist of the summary (tmp + fsync + os.replace)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def consolidated_table(summaries: dict) -> str:
    """Multi-task consolidated table: {task_name: telemetry_summary()}."""
    header = (
        f"{'task':<20}{'requests':>9}{'zero-LLM':>10}{'fast µs':>10}"
        f"{'oracle ms':>11}{'audits':>8}{'fallbacks':>11}{'hard-fail':>11}"
        f"{'tokens saved':>14}{'usd saved':>12}"
    )
    lines = ["=" * 116, header, "-" * 116]
    totals = dict(requests=0, fast=0, audits=0, fb=0, hard=0, tokens=0, usd=0.0)
    priced = False
    for name, s in summaries.items():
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
        usd_cell = "n/a" if usd is None else "$" + format(usd, ".6f")
        lines.append(
            f"{name:<20}{s['total_requests']:>9}"
            f"{s['sampling_savings_ratio']:>10.1%}"
            f"{s['fast_path_latency_ms_avg'] * 1000:>10.1f}"
            f"{s['llm_latency_ms_avg']:>11.1f}"
            f"{s['shadow_audits_run']:>8}{s['fallback_served']:>11}"
            f"{s['hard_failures']:>11}"
            f"{s['estimated_tokens_saved']:>14}"
            f"{usd_cell:>12}"
        )
    ratio = (totals["fast"] / totals["requests"]) if totals["requests"] else 0.0
    total_usd = "$" + format(totals["usd"], ".6f") if priced else "n/a"
    lines.append("-" * 116)
    lines.append(
        f"{'TOTAL':<20}{totals['requests']:>9}{ratio:>10.1%}{'':>10}{'':>11}"
        f"{totals['audits']:>8}{totals['fb']:>11}{totals['hard']:>11}"
        f"{totals['tokens']:>14}"
        f"{total_usd:>12}"
    )
    lines.append("=" * 116)
    return "\n".join(lines)
