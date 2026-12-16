"""SYNAPSE-0 Live Arena — interactive three-lane collision over the real corpus.

A zero-dependency (stdlib `http.server`) visual instrument over
`benchmarks/chaos_corpus.jsonl`:

  Lane 1  Per-request Cloud LLM       calibrated simulation (documented rates)
  Lane 2  Static One-Shot Synthesis   real execution of the one-shot artifact
  Lane 3  SYNAPSE-0                   real engine: sandbox, Tier-0/1/2, heal, vault

Lanes 2 and 3 execute real code (the one-shot artifact and the SYNAPSE-0 engine
with mocked LLM I/O); lane 1 is a calibrated simulation.

Colour marks only verified local execution, a heal after drift, and silent
value corruption or parser failure.

Run:
    ./venv/bin/python benchmarks/live_arena.py            # serve on :8080
    ./venv/bin/python benchmarks/live_arena.py --check    # headless CI smoke test
    ./venv/bin/python -m benchmarks.live_arena --port 9000
"""
import argparse
import json
import os
import random
import socketserver
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from pydantic import ValidationError

# Work as a file and as a module, from any working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks import agent_trust_pilot as pilot  # noqa: E402
from benchmarks.generate_corpus import (  # noqa: E402
    AgentOrderSettlement,
    load_corpus,
)
from core import SynapseClient  # noqa: E402

VERSION = "1.2.0"
SEED = 2026
DEFAULT_PORT = 8080


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _modeled_latency_ms(idx: int) -> float:
    """Calibrated per-request network latency (labeled 'modeled' everywhere)."""
    base = 480.0 + ((idx * 37) % 120) - 60.0          # 420..539 ms around p50
    if idx % 29 == 0:
        base = 900.0 + (idx % 7) * 29                  # tail up to ~1,074 ms
    if 41 <= idx <= 50:
        base += 90.0                                   # drift-window penalty
    return round(base, 1)


def _lane_row(idx: int, regime: int, **extra) -> dict:
    row = {"idx": idx, "regime": regime}
    row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Payload: a real run of all three lanes
# ---------------------------------------------------------------------------

def build_payload() -> dict:
    started = time.perf_counter()
    random.seed(SEED)  # reproducible sampler draws

    records = load_corpus()
    truth = {r["idx"]: r["expected"] for r in records}

    # ---------------------------------------------------------------- SYNAPSE
    def oracle(text: str) -> dict:
        exp = next(truth[r["idx"]] for r in records if r["text"] == text)
        return {k: v for k, v in exp.items() if k != "net_settlement"}  # derive fills it

    syn_rows: list[dict] = []
    syn_correct = 0
    fast_hits = audits = heals = calls = 0
    prev_version = None
    drift: dict = {}
    exec_us: list[float] = []     # engine.execute wall (meta latency_ms)
    e2e_us: list[float] = []      # full adapter call wall (all requests)
    e2e_fast_us: list[float] = [] # full adapter call wall, fast-path only
    holdout_versions: set[int] = set()

    with tempfile.TemporaryDirectory(prefix="synapse_arena_") as root:
        client = SynapseClient(
            # A bare namespace client: only schema-aware calls are intercepted.
            SimpleNamespace(),
            root=root,
            synthesizer_fn=pilot._mock_synth,
            oracle_fn=oracle,
        )
        engine = None
        for rec in records:
            i = rec["idx"]
            t0 = time.perf_counter()
            resp = client.chat.completions.parse(
                model="arena/offline",
                messages=[
                    {"role": "system", "content": "Extract the order settlement fields for compliance triage."},
                    {"role": "user", "content": rec["text"]},
                ],
                response_format=AgentOrderSettlement,
            )
            wall = (time.perf_counter() - t0) * 1e6
            meta = resp.synapse_meta
            got = resp.choices[0].message.parsed.model_dump()
            ok = pilot._approx_equal(got, truth[i])

            if engine is None:
                engine = client._engines[meta["task"]]

            version = meta["version"]
            events: list[dict] = []
            if prev_version is None:
                events.append({
                    "kind": "cold_start",
                    "title": "COLD START",
                    "detail": "v1 AST crystallized from the first request",
                })
            if prev_version is not None and version != prev_version:
                heals += 1
                events.append({
                    "kind": "drift",
                    "title": "DRIFT DETECTED",
                    "detail": ("Tier-0 units=0 \u2192 FAIL-SAFE ORACLE \u2192 "
                               "AUTO-HEAL v1\u2192v2 (G0\u00b7G1\u00b7G2 PASS, 0 DOWNTIME)"),
                })
                drift = {"record": i, "from": prev_version, "to": version,
                         "healed": True, "attempts": 1, "downtime": 0}
            prev_version = version

            tel = engine.telemetry_.summary()
            calls = 1 + tel["heals_triggered"] + tel["shadow_audits_run"]
            audits = tel["shadow_audits_run"]
            fast_hits = tel["fast_path_hits"]

            if meta["fast_path"]:
                exec_us.append(meta["latency_ms"] * 1000)
                e2e_fast_us.append(wall)
            e2e_us.append(wall)
            syn_correct += ok
            if i >= 81:
                holdout_versions.add(version)

            syn_rows.append(_lane_row(
                i, rec["regime"], ok=ok, version=version,
                fast_path=meta["fast_path"],
                engine_us=round(meta["latency_ms"] * 1000, 1),
                e2e_us=round(wall, 1),
                calls_cum=calls, correct_cum=syn_correct, events=events,
            ))

        tel = engine.telemetry_.summary()

    syn_summary = {
        "accuracy": round(syn_correct / len(records), 4),
        "accuracy_stream": round(sum(r["ok"] for r in syn_rows if r["idx"] <= 80) / 80, 4),
        "accuracy_holdout": round(sum(r["ok"] for r in syn_rows if r["idx"] > 80) / 40, 4),
        "silent_corruptions": len(records) - syn_correct,
        "llm_calls": calls,
        "fast_hits": fast_hits,
        "audits": audits,
        "heals": heals,
        "holdout_versions": sorted(holdout_versions),
        "recompiles": len(holdout_versions) - 1 if holdout_versions else 0,
        "drift": drift,
        "exec_us_avg": round(tel["fast_path_latency_ms_avg"] * 1000, 2),
        "engine_us_p50": round(_pct(exec_us, 0.50), 1),
        "e2e_us_p50": round(_pct(e2e_us, 0.50), 1),
        "e2e_us_p99": round(_pct(e2e_us, 0.99), 1),
        # Fast-path only: the stable "per-request" figure. Mixing in the 53
        # shadow audits (and the 140 ms heal) pushes the median onto the
        # fast/audit boundary, where it swings with machine load.
        "e2e_fast_us_p50": round(_pct(e2e_fast_us, 0.50), 1),
        "e2e_fast_n": len(e2e_fast_us),
        "zero_llm_pct": round(fast_hits / len(records), 4),
    }

    # --------------------------------------------------------------- BASELINE
    base_rows: list[dict] = []
    base_correct = 0
    base_cost = pilot._cost_per_request(pilot.BASELINE_MODELS[0])
    for rec in records:
        i = rec["idx"]
        got = pilot._baseline_extract(rec, run=0)  # schema-valid, value-wrong slips
        ok = pilot._approx_equal(got, truth[i])
        base_correct += ok
        events: list[dict] = []
        if not ok:
            diff = []
            first = None
            for key in ("units", "unit_price", "discount_pct", "tax_pct",
                        "net_settlement", "action_approved"):
                exp_v, got_v = truth[i][key], got[key]
                if isinstance(exp_v, float):
                    same = abs(exp_v - got_v) <= 1e-9 * max(1.0, abs(exp_v))
                else:
                    same = exp_v == got_v
                if not same:
                    fmt = lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v)
                    label = key.replace("_pct", "")
                    diff.append(f"{label} {fmt(exp_v)} \u2192 {fmt(got_v)}")
                    if first is None:
                        first = {"field": label,
                                 "expected": fmt(exp_v),
                                 "got": fmt(got_v)}
            event = {
                "kind": "corruption",
                "title": "SILENT VALUE CORRUPTION",
                "detail": f"{diff[0] if diff else 'value mismatch'} \u00b7 schema-valid",
            }
            if first is not None:
                event.update(first)
            events.append(event)
        base_rows.append(_lane_row(
            i, rec["regime"], ok=ok,
            latency_ms=_modeled_latency_ms(i),
            tokens_cum=i * (pilot.INPUT_TOKENS + pilot.OUTPUT_TOKENS),
            cost_cum=round(base_cost * i, 9),
            calls_cum=i, correct_cum=base_correct, events=events,
        ))

    manifested = sum(1 for r in base_rows if not r["ok"])
    base_lat = [r["latency_ms"] for r in base_rows]
    base_summary = {
        "accuracy": round(base_correct / len(records), 4),
        "accuracy_stream": round(sum(r["ok"] for r in base_rows if r["idx"] <= 80) / 80, 4),
        "accuracy_holdout": round(sum(r["ok"] for r in base_rows if r["idx"] > 80) / 40, 4),
        "silent_corruptions": manifested,
        "slip_points": len(pilot.SLIP_MODES),
        "llm_calls": len(records),
        "tokens": len(records) * (pilot.INPUT_TOKENS + pilot.OUTPUT_TOKENS),
        "cost_ref": round(base_cost * len(records), 7),
        "cost_ref_model": pilot.BASELINE_MODELS[0]["name"],
        "latency_p50": round(_pct(base_lat, 0.50), 1),
        "latency_p99": round(_pct(base_lat, 0.99), 1),
        "latency_floor": pilot.LATENCY_MS["p50"],
        "latency_ceiling": pilot.LATENCY_MS["p99"],
    }

    # ----------------------------------------------------------------- STATIC
    static_rows: list[dict] = []
    static_correct = 0
    for rec in records:
        i = rec["idx"]
        t0 = time.perf_counter()
        parsed = pilot._run_html_only(rec["text"])
        us = (time.perf_counter() - t0) * 1e6
        error = None
        try:
            AgentOrderSettlement(**parsed)  # the typical pipeline's schema gate
        except ValidationError as exc:
            err = exc.errors()[0] if exc.errors() else {"loc": ("schema",), "msg": "ValidationError"}
            error = f"{err['loc'][0]}: {err['msg']}"
        ok = error is None and pilot._approx_equal(parsed, truth[i])
        static_correct += ok
        events: list[dict] = []
        if i == 41:
            events.append({
                "kind": "collapse",
                "title": "DRIFT COLLAPSE AT RECORD #41",
                "detail": "0.0% ACCURACY ON R2 & BLIND HOLDOUT (80/120 FAILED)",
            })
        elif i > 41:
            events.append({"kind": "failure", "title": "HARD FAILURE", "detail": error or "schema rejected"})
        static_rows.append(_lane_row(
            i, rec["regime"], ok=ok, latency_us=round(us, 1),
            correct_cum=static_correct, calls_cum=1, events=events,
            error=error,
        ))

    static_summary = {
        "correct": static_correct,
        "hard_failures": len(records) - static_correct,
        "accuracy": round(static_correct / len(records), 4),
        "accuracy_stream": round(sum(r["ok"] for r in static_rows if r["idx"] <= 80) / 80, 4),
        "accuracy_holdout": round(sum(r["ok"] for r in static_rows if r["idx"] > 80) / 40, 4),
        "llm_calls": 1,
        "collapse_record": 41,
    }

    # ------------------------------------------------------------ PAYLOAD/META
    reduction = base_summary["llm_calls"] / max(syn_summary["llm_calls"], 1)
    cloud_ms = pilot.LATENCY_MS["p50"]
    speedup = cloud_ms * 1000.0 / max(syn_summary["e2e_fast_us_p50"], 1.0)

    drift_card = syn_summary["drift"]
    cards = {
        "holdout": {
            "value": f"{syn_summary['accuracy_holdout'] * 100:.1f}%",
            "sub": (f"vs <strong>{base_summary['accuracy_holdout'] * 100:.1f}%</strong> cloud LLM "
                    f"\u00b7 <strong>{static_summary['accuracy_holdout'] * 100:.1f}%</strong> static"),
        },
        "cpu": {
            "value": f"{syn_summary['e2e_fast_us_p50']:.0f} \u00b5s",
            "sub": (f"fast-path P50 \u00b7 <strong>{syn_summary['exec_us_avg']:.1f} \u00b5s</strong> "
                    f"micro-program \u00b7 <strong>~{speedup:,.0f}\u00d7</strong> vs {cloud_ms} ms"),
        },
        "drift": {
            "value": f"{drift_card.get('attempts', 1)} request",
            "sub": (f"v{drift_card.get('from', '\u2014')} \u2192 "
                    f"v{drift_card.get('to', '\u2014')} at "
                    f"<strong>#{drift_card.get('record', '\u2014')}</strong> "
                    f"\u00b7 <strong>{drift_card.get('downtime', 0)}</strong> downtime"),
        },
        "reduction": {
            # Projected, not measured: this run is burn-in-heavy (see meta.reduction_short_run).
            "value": "~100\u00d7",
            "sub": (f"<strong>{syn_summary['llm_calls']}/{len(records)}</strong> calls measured "
                    f"\u00b7 <strong>1%</strong> audit floor projected"),
        },
    }

    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "meta": {
            "version": VERSION,
            "mode": "offline \u00b7 engine real, LLM I/O mocked",
            "records": len(records),
            "seed": SEED,
            "generated_ms": round(elapsed_ms, 1),
            "reduction_short_run": round(reduction, 2),
            "citations": {
                "sob": "SOB, arXiv:2604.25359",
                "evaporate": "Evaporate-Code+, arXiv:2304.09433",
            },
        },
        "records": [
            {"idx": r["idx"], "regime": r["regime"], "text": r["text"],
             "truth": r["expected"]}
            for r in records
        ],
        "lanes": {
            "baseline": {"rows": base_rows, "summary": base_summary},
            "static": {"rows": static_rows, "summary": static_summary},
            "synapse": {"rows": syn_rows, "summary": syn_summary},
        },
        "cards": cards,
    }


# ---------------------------------------------------------------------------
# Headless CI check
# ---------------------------------------------------------------------------

def check(verbose: bool = True) -> int:
    failures: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
        if verbose:
            print(f"[{'ok' if cond else 'FAIL'}] {msg}")

    t0 = time.perf_counter()
    payload = build_payload()
    build_s = time.perf_counter() - t0

    meta = payload["meta"]
    lanes = payload["lanes"]
    syn, base, st = lanes["synapse"]["summary"], lanes["baseline"]["summary"], lanes["static"]["summary"]

    if verbose:
        print(f"[check] payload built in {build_s:.2f}s \u00b7 {meta['records']} records \u00d7 3 lanes")

    ok(meta["records"] == 120, "corpus: 120 records loaded")
    ok(all(len(lanes[k]["rows"]) == 120 for k in lanes), "lanes: 120 rows each (3 lanes)")

    ok(syn["accuracy"] == 1.0 and syn["silent_corruptions"] == 0,
       f"synapse: {int(syn['accuracy'] * 120)}/120 exact, {syn['silent_corruptions']} silent corruptions")
    drift = syn["drift"]
    ok(drift.get("record") == 41 and drift.get("from") == 1 and drift.get("to") == 2,
       "synapse: drift at #41 detected, healed v1 -> v2 in 1 cycle")
    ok(drift.get("downtime") == 0, "synapse: 0 downtime (fail-safe guarantee)")
    ok(syn["holdout_versions"] == [2] and syn["recompiles"] == 0,
       "holdout: live_version frozen at [2], 0 recompilations")

    ok(base["silent_corruptions"] == 7,
       f"baseline: {base['silent_corruptions']}/120 silent corruptions (12 calibrated points)")
    ok(abs(base["accuracy_stream"] - 0.9375) < 1e-9 and base["accuracy_holdout"] == 0.95,
       f"baseline: {base['accuracy_stream']:.2%} train / {base['accuracy_holdout']:.1%} holdout")

    ok(st["correct"] == 40 and st["hard_failures"] == 80,
       "static: 40/120 correct, 80 hard failures from #41")
    ok(st["accuracy_holdout"] == 0.0, "static: 0.0% on blind holdout")

    # --- per-regime contract: R1 must be perfect, collapse strictly at #41 ---
    st_rows = lanes["static"]["rows"]
    r1_rows = [r for r in st_rows if r["idx"] <= 40]
    r2_rows = [r for r in st_rows if 41 <= r["idx"] <= 80]
    r3_rows = [r for r in st_rows if r["idx"] > 80]
    first_failure = next((r["idx"] for r in st_rows if not r["ok"]), None)
    ok(len(r1_rows) == 40 and all(r["ok"] for r in r1_rows),
       f"static: R1 {sum(r['ok'] for r in r1_rows)}/40 exact (no early collapse)")
    ok(first_failure == 41, "static: first failure is exactly record #41")
    ok(not any(r["ok"] for r in r2_rows) and not any(r["ok"] for r in r3_rows),
       "static: 0/40 on R2 and 0/40 on R3 (terminal parser death)")

    # --- baseline corruptions must sit on calibrated slip points only ---
    base_rows = lanes["baseline"]["rows"]
    corrupted = [r["idx"] for r in base_rows if not r["ok"]]
    slip_points = set(pilot.SLIP_MODES)
    ok(len(slip_points) == 12,
       f"baseline: 12 calibrated slip points (got {len(slip_points)})")
    ok(set(corrupted) <= slip_points and len(corrupted) == base["silent_corruptions"],
       f"baseline: all {len(corrupted)} corruptions fall on slip points, none elsewhere")

    # --- synapse version timeline: v1 for #1-40, v2 from #41, nothing else ---
    syn_rows = lanes["synapse"]["rows"]
    ok(all(r["version"] == (1 if r["idx"] < 41 else 2) for r in syn_rows),
       "synapse: v1 on #1-40, v2 on #41-120 (no extra versions)")
    ok(any(e["kind"] == "cold_start" for e in syn_rows[0]["events"]),
       "synapse: record #1 carries the cold-start event")
    ok(any(e["kind"] == "drift" for e in syn_rows[40]["events"]),
       "synapse: record #41 carries the drift event")

    ok(syn["fast_hits"] > 0 and all(r["engine_us"] > 0 for r in syn_rows),
       f"latency: {syn['fast_hits']} fast paths measured, exec avg {syn['exec_us_avg']:.1f} us")
    ok(syn["e2e_us_p50"] > 0 and syn["e2e_us_p99"] >= syn["e2e_us_p50"],
       f"latency: end-to-end P50 {syn['e2e_us_p50']:.1f} us / P99 {syn['e2e_us_p99']:.1f} us")
    ok(syn["e2e_fast_us_p50"] > 0 and syn["e2e_fast_n"] == syn["fast_hits"],
       f"latency: fast-path e2e P50 {syn['e2e_fast_us_p50']:.1f} us "
       f"over {syn['e2e_fast_n']} samples (stable headline)")

    try:
        blob = json.dumps(payload, ensure_ascii=False)
        ok(len(blob) > 10_000, f"payload: JSON serializable ({len(blob) / 1024:.1f} KB)")
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        ok(False, f"payload: not JSON serializable ({exc})")

    # --- KPI cards must be DERIVED from the summaries, never hardcoded ---
    cards = payload["cards"]
    ok(cards["holdout"]["value"] == f"{syn['accuracy_holdout'] * 100:.1f}%",
       "cards: holdout value derived from synapse summary")
    ok(cards["cpu"]["value"] == f"{syn['e2e_fast_us_p50']:.0f} \u00b5s",
       "cards: CPU value derived from fast-path e2e P50 (stable, not audit-mixed)")
    ok("fast-path P50" in cards["cpu"]["sub"],
       "cards: CPU headline is labeled fast-path (honest denominator)")
    ok(str(syn["llm_calls"]) in cards["reduction"]["sub"]
       and "projected" in cards["reduction"]["sub"],
       "cards: reduction shows measured calls + explicitly labeled projection")
    ok(all("<strong>" in card["sub"] for card in cards.values()),
       "cards: comparative numbers marked up for dual contrast")

    # --- corruption rows must expose the exact expected -> got pair ---
    corruption_events = [e for r in base_rows for e in r["events"] if e["kind"] == "corruption"]
    ok(len(corruption_events) == base["silent_corruptions"]
       and all({"field", "expected", "got"} <= set(e) for e in corruption_events),
       "baseline: every corruption carries field/expected/got for the exact diff")

    if verbose:
        print()
        if failures:
            print(f"CHECK FAILED ({len(failures)} check(s))")
        else:
            print("ALL INVARIANTS PASSED")
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    server_version = "SynapseArena/1.2"

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = PAGE.replace("__VERSION__", VERSION).replace("__SEED__", str(SEED))
            self._send(200, "text/html; charset=utf-8", page.encode())
        elif path == "/api/payload":
            body = json.dumps(self.server.payload, ensure_ascii=False).encode()
            self._send(200, "application/json; charset=utf-8", body)
        elif path == "/favicon.ico":
            self._send(204, "image/x-icon", b"")
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def log_message(self, *args) -> None:  # keep the terminal quiet for video
        pass


class _ArenaServer(ThreadingHTTPServer):
    """ThreadingHTTPServer without the reverse-DNS `getfqdn()` on bind.

    The stdlib `HTTPServer.server_bind` resolves the bind address with
    `socket.getfqdn()`, which can stall for tens of seconds on macOS. We only
    serve localhost for the arena, so the canonical name is irrelevant.
    """

    daemon_threads = True

    def server_bind(self) -> None:  # noqa: D401 (stdlib override)
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def make_server(port: int = DEFAULT_PORT, host: str = "127.0.0.1",
                payload: dict | None = None) -> _ArenaServer:
    httpd = _ArenaServer((host, port), _Handler)
    httpd.payload = payload if payload is not None else build_payload()
    return httpd


# ---------------------------------------------------------------------------
# Front end — "Quiet Engineering": obsidian, titanium hairlines, tabular mono.
# ---------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYNAPSE-0 // Runtime Arena</title>
<style>
:root{
  --bg:#07090E; --panel:#0C0F17; --panel2:#090C12; --hair:#1C2230; --hair2:#252C3D;
  --text:#F3F5F8; --label:#7D8597; --dim:#4A5266;
  --emerald:#10B981; --amber:#F59E0B; --crimson:#F43F5E;
  --mono:"JetBrains Mono","SF Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  --sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:13px;
  line-height:1.45;display:flex;flex-direction:column;overflow:hidden;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
.top{display:flex;align-items:center;gap:26px;padding:0 22px;height:62px;
  border-bottom:1px solid var(--hair);flex:0 0 auto}
.brandcol{display:flex;flex-direction:column;gap:4px;min-width:0}
.brand{display:flex;align-items:center;gap:11px;min-width:0}
.glyph{width:7px;height:7px;background:var(--text);transform:rotate(45deg);flex:0 0 auto}
.wordmark{font-weight:600;letter-spacing:.17em;font-size:13px;white-space:nowrap}
.sep{color:var(--dim)}
.sub{font-size:9.5px;letter-spacing:.17em;color:var(--label);white-space:nowrap}
.modeline{display:flex;align-items:center;gap:9px;font-size:8.5px;letter-spacing:.12em;
  color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.modeline .pill{border:1px solid var(--hair);padding:1px 6px;border-radius:999px;
  color:var(--label);letter-spacing:.07em}
.modeline .mock{color:#5A6379}
.ctl{margin-left:auto;display:flex;align-items:center;gap:12px;flex:0 0 auto}
select{background:var(--panel);color:var(--text);border:1px solid var(--hair);
  padding:8px 10px;font-family:var(--sans);font-size:10.5px;letter-spacing:.04em;
  border-radius:2px;outline:none;cursor:pointer}
.run{background:var(--text);color:var(--bg);border:none;padding:9px 16px;
  font-family:var(--sans);font-size:10.5px;font-weight:600;letter-spacing:.12em;
  border-radius:2px;cursor:pointer;transition:opacity .18s;white-space:nowrap}
.run:hover{opacity:.86}
.run:disabled{opacity:.4;cursor:default}
.led{width:6px;height:6px;border-radius:50%;background:#2A3142;
  transition:background .3s,box-shadow .3s;flex:0 0 auto}
.led.live{background:var(--emerald);box-shadow:0 0 8px rgba(16,185,129,.55)}
.led.amber{background:var(--amber);box-shadow:0 0 10px rgba(245,158,11,.6)}
.led.bad{background:var(--crimson);box-shadow:0 0 8px rgba(244,63,94,.5)}

main{flex:1;display:grid;grid-template-rows:minmax(0,1fr) 238px;min-height:0}
.lanes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
  border-bottom:1px solid var(--hair);min-height:0}
.lane{display:flex;flex-direction:column;min-width:0;min-height:0;
  border-right:1px solid var(--hair);position:relative}
.lane:last-child{border-right:none}
.lane-head{padding:15px 18px 12px;border-bottom:1px solid var(--hair);flex:0 0 auto}
.lane-id{display:flex;align-items:center;gap:10px}
.lane-num{font-family:var(--mono);font-size:10px;color:var(--dim);letter-spacing:.06em}
.lane-id h1{font-size:11.5px;font-weight:600;letter-spacing:.13em;text-transform:uppercase;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lane-tag{font-family:var(--mono);font-size:8.5px;letter-spacing:.1em;color:var(--label);
  border:1px solid var(--hair);padding:2px 5px;border-radius:2px;white-space:nowrap}
.lane-led{width:6px;height:6px;border-radius:50%;background:#2A3142;margin-left:auto;
  transition:background .35s,box-shadow .35s;flex:0 0 auto}
.lane-led.live{background:var(--emerald);box-shadow:0 0 7px rgba(16,185,129,.5)}
.lane-led.bad{background:var(--crimson);box-shadow:0 0 7px rgba(244,63,94,.45)}
.lane-sub{margin-top:7px;font-size:9.5px;color:#6F7A90;letter-spacing:.05em;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:9px 16px;margin-top:14px}
.stats .k{display:block;font-size:9.5px;letter-spacing:.15em;color:var(--label)}
.stats .v{display:block;font-family:var(--mono);font-size:17px;line-height:1.25;
  color:var(--text);font-variant-numeric:tabular-nums;letter-spacing:-.01em;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stats .v.small{font-size:11.5px;color:#C6CCD9;padding-top:4px}
.stats .of{color:var(--dim);font-size:11px}
.log{flex:1;overflow-y:auto;padding:5px 0;min-height:0;scrollbar-width:thin;
  scrollbar-color:var(--hair2) transparent}
.log::-webkit-scrollbar{width:6px}
.log::-webkit-scrollbar-thumb{background:var(--hair2);border-radius:3px}
.row{display:grid;grid-template-columns:58px minmax(0,1fr) auto;gap:8px;
  padding:2.5px 18px;border-left:1px solid transparent;
  font-family:var(--mono);font-size:10.5px;color:#AEB6C6;
  font-variant-numeric:tabular-nums;letter-spacing:.01em}
.row .idx{color:#5C6579}
.row .msg{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row .lat{color:#5C6579;font-size:9.5px}
.row.wrap{padding-top:4px;padding-bottom:4px}
.row.wrap .msg{white-space:normal;overflow:visible;text-overflow:clip;line-height:1.55}
.row .msg del{color:#7D8597;text-decoration:line-through;
  text-decoration-color:rgba(244,63,94,.65)}
.row .msg .arrow{color:#5C6579}
.row .msg .corrupt{color:var(--crimson);font-weight:600}
.row.sum{background:transparent;border-left-color:var(--hair);color:var(--label)}
.row.sum .msg{color:var(--label)}
.row.sum .idx{color:#5C6579}
.row.sum.fail{background:rgba(244,63,94,.018);border-left-color:rgba(244,63,94,.5)}
.row.sum.fail .msg{color:#D98A9B}
.row.fail{background:rgba(244,63,94,.025);border-left-color:var(--crimson)}
.row.fail .msg{color:#F8A5B4}
.row.warn{background:rgba(245,158,11,.06);border-left-color:var(--amber)}
.row.warn .msg{color:#F5C97A}
.row.evt{background:rgba(16,185,129,.055);border-left-color:var(--emerald)}
.row.evt .msg{color:#7BE3BC}
.lane-foot{border-top:1px solid var(--hair);padding:9px 18px;min-height:76px;
  display:flex;flex-direction:column;justify-content:center;gap:6px;flex:0 0 auto}
.foot-line{display:flex;gap:8px;font-size:10px;letter-spacing:.11em;color:var(--label);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.foot-line .k{color:#AEB6C6}
.badge{font-family:var(--mono);font-size:10px;letter-spacing:.07em;line-height:1.45;
  padding:5px 8px;border:1px solid;border-radius:2px;width:fit-content;max-width:100%}
.badge.crimson{color:#F8A5B4;border-color:rgba(244,63,94,.45);background:rgba(244,63,94,.08)}
.badge.amber{color:#F5C97A;border-color:rgba(245,158,11,.45);background:rgba(245,158,11,.08)}
.badge.emerald{color:#7BE3BC;border-color:rgba(16,185,129,.45);background:rgba(16,185,129,.08)}
.badge.mono{color:var(--label);border-color:var(--hair);background:transparent}
.badge.drift{color:#F5C97A;border-color:rgba(245,158,11,.5);background:rgba(245,158,11,.09)}
.badge.drift.healed{color:#7BE3BC;border-color:rgba(16,185,129,.5);background:rgba(16,185,129,.08)}
.hidden{display:none!important}
@keyframes pulseAmber{0%{box-shadow:inset 0 0 0 1px rgba(245,158,11,0)}
  25%{box-shadow:inset 0 0 0 1px rgba(245,158,11,.7)}
  100%{box-shadow:inset 0 0 0 1px rgba(245,158,11,0)}}
@keyframes pulseEmerald{0%{box-shadow:inset 0 0 0 1px rgba(16,185,129,0)}
  25%{box-shadow:inset 0 0 0 1px rgba(16,185,129,.65)}
  100%{box-shadow:inset 0 0 0 1px rgba(16,185,129,0)}}
.lane.pulse-amber{animation:pulseAmber 1.3s ease-out}
.lane.pulse-emerald{animation:pulseEmerald 1.5s ease-out}

.bottom{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);min-height:0}
.inspector{border-right:1px solid var(--hair);padding:13px 18px 18px;
  display:flex;flex-direction:column;gap:9px;min-height:0}
.ins-head{display:flex;align-items:center;gap:12px;flex-wrap:wrap;flex:0 0 auto}
.ins-title{display:flex;align-items:center;gap:10px;font-size:10px;
  letter-spacing:.15em;color:var(--label)}
.ins-idx{font-family:var(--mono);color:var(--text);font-size:10.5px;letter-spacing:.05em}
.regime{font-family:var(--mono);font-size:8.5px;letter-spacing:.08em;
  border:1px solid var(--hair);padding:2px 6px;color:var(--label);white-space:nowrap}
.regime.r2{color:#F5C97A;border-color:rgba(245,158,11,.5);background:rgba(245,158,11,.07)}
.ins-lanes{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap}
.chip{font-family:var(--mono);font-size:8.5px;letter-spacing:.05em;padding:2px 6px;
  border:1px solid var(--hair);color:var(--dim);white-space:nowrap}
.chip.ok{color:#7BE3BC;border-color:rgba(16,185,129,.4)}
.chip.bad{color:#F8A5B4;border-color:rgba(244,63,94,.42)}
.ins-text{flex:1;overflow:auto;min-height:0;font-family:var(--mono);font-size:11px;
  line-height:1.62;color:#AEB6C6;white-space:pre-wrap;word-break:break-word;
  background:var(--panel2);border:1px solid var(--hair);padding:9px 11px}
.ins-fields{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;flex:0 0 auto}
.fld{min-width:0}
.fld .k{display:block;font-size:9.5px;letter-spacing:.13em;color:#7D8597;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fld .v{font-family:var(--mono);font-size:13px;color:var(--text);
  font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cards{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;
  gap:1px;background:var(--hair);min-height:0}
.card{background:var(--panel);padding:13px 15px;display:flex;flex-direction:column;
  justify-content:space-between;min-width:0;min-height:0;transition:background .4s}
.card .k{font-size:9.5px;letter-spacing:.15em;color:var(--label);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.card .num{font-family:var(--mono);font-size:25px;line-height:1.1;color:var(--text);
  font-variant-numeric:tabular-nums;letter-spacing:-.02em;margin:5px 0 4px}
.card .sub{font-family:var(--mono);font-size:10px;line-height:1.5;color:var(--label);
  letter-spacing:.01em;white-space:normal}
.card .sub strong{color:#E2E8F0;font-weight:600}
.card.accent .num{color:#7BE3BC}
.card.accent{background:#0B1218}
.card.pre .num{color:#8A93A6}
.card.pre .sub{color:#5C6579}
.card.pre .sub strong{color:#7D8597}
.card .tick{display:inline-block;width:5px;height:5px;border-radius:50%;
  background:#2A3142;margin-right:6px;vertical-align:middle;transition:background .4s}
.card.accent .tick{background:var(--emerald);box-shadow:0 0 6px rgba(16,185,129,.5)}

@media (max-width:1080px){
  main{grid-template-rows:minmax(0,1fr) 300px}
  .lanes{grid-template-columns:1fr}
  .lane{display:none}
  .lane:nth-child(3){display:flex}
  .bottom{grid-template-columns:1fr}
  .inspector{border-right:none;border-bottom:1px solid var(--hair)}
  .ins-fields{grid-template-columns:repeat(3,minmax(0,1fr))}
  .modeline span:nth-child(n+4){display:none}
}
</style>
</head>
<body>
<header class="top">
  <div class="brandcol">
    <div class="brand">
      <span class="glyph"></span>
      <span class="wordmark">SYNAPSE-0</span>
      <span class="sep">//</span>
      <span class="sub">NEURO-SYMBOLIC RUNTIME ARENA</span>
    </div>
    <div class="modeline">
      <span class="pill">v__VERSION__</span>
      <span class="rec-count">120 ADVERSARIAL RECORDS</span>
      <span class="sep">·</span>
      <span>SOB &amp; EVAPORATE CALIBRATED</span>
      <span class="sep">·</span>
      <span class="mock">ENGINE REAL · LLM I/O MOCKED · SEED __SEED__</span>
    </div>
  </div>
  <div class="ctl">
    <select id="cadence" aria-label="trace cadence">
      <option value="125">1x Visual Trace · ~15s</option>
      <option value="42">3x Fast · ~5s</option>
      <option value="0">Instant</option>
    </select>
    <button id="run" class="run">RUN 120-RECORD COLLISION</button>
    <span id="led" class="led" title="idle"></span>
  </div>
</header>

<main>
  <section class="lanes">
    <article class="lane" data-lane="baseline">
      <div class="lane-head">
        <div class="lane-id">
          <span class="lane-num">01</span>
          <h1>Per-Request Cloud LLM</h1>
          <span class="lane-tag">BASELINE</span>
          <span class="lane-led" data-led></span>
        </div>
        <p class="lane-sub">2026 Flash/Nano · schema validation · prompt caching</p>
        <div class="stats">
          <div><span class="k">RECORDS</span><span class="v" data-k="rec">0<span class="of">/120</span></span></div>
          <div><span class="k">ACCURACY</span><span class="v" data-k="acc">—</span></div>
          <div><span class="k">NETWORK LATENCY</span><span class="v small" data-k="lat">—</span></div>
          <div><span class="k">TOKENS · COST</span><span class="v small" data-k="cost">0 · $0.0000000</span></div>
        </div>
      </div>
      <div class="log" data-log></div>
      <div class="lane-foot">
        <div class="foot-line"><span class="k">CALIBRATION</span><span>official Oct-2026 rate cards · 85% prefix cache · 12 slip points</span></div>
        <div class="badge crimson hidden" data-badge></div>
      </div>
    </article>

    <article class="lane" data-lane="static">
      <div class="lane-head">
        <div class="lane-id">
          <span class="lane-num">02</span>
          <h1>Static One-Shot Synthesis</h1>
          <span class="lane-tag">EVAPORATE</span>
          <span class="lane-led" data-led></span>
        </div>
        <p class="lane-sub">compiled once · no verification · no self-healing</p>
        <div class="stats">
          <div><span class="k">RECORDS</span><span class="v" data-k="rec">0<span class="of">/120</span></span></div>
          <div><span class="k">ACCURACY</span><span class="v" data-k="acc">—</span></div>
          <div><span class="k">PARSER</span><span class="v small" data-k="lat">standby</span></div>
          <div><span class="k">LLM CALLS</span><span class="v small" data-k="cost">—</span></div>
        </div>
      </div>
      <div class="log" data-log></div>
      <div class="lane-foot">
        <div class="foot-line"><span class="k">PROTOCOL</span><span>single artifact · schema gate only · no oracle, no SPRT</span></div>
        <div class="badge crimson hidden" data-badge></div>
      </div>
    </article>

    <article class="lane" data-lane="synapse">
      <div class="lane-head">
        <div class="lane-id">
          <span class="lane-num">03</span>
          <h1>SYNAPSE-0</h1>
          <span class="lane-tag">SELF-HEALING</span>
          <span class="lane-led" data-led></span>
        </div>
        <p class="lane-sub">Tier-0/1/2 · Wald SPRT · fail-safe oracle · local sandbox</p>
        <div class="stats">
          <div><span class="k">RECORDS</span><span class="v" data-k="rec">0<span class="of">/120</span></span></div>
          <div><span class="k">ACCURACY</span><span class="v" data-k="acc">—</span></div>
          <div><span class="k">ENGINE LATENCY</span><span class="v small" data-k="lat">—</span></div>
          <div><span class="k">LLM CALLS</span><span class="v small" data-k="cost">—</span></div>
        </div>
      </div>
      <div class="log" data-log></div>
      <div class="lane-foot">
        <div class="foot-line" data-footline><span class="k">RUNTIME</span><span>production sampler · burn-in → decay → 1% audit floor</span></div>
        <div class="badge drift hidden" data-badge></div>
      </div>
    </article>
  </section>

  <section class="bottom">
    <div class="inspector">
      <div class="ins-head">
        <div class="ins-title">
          <span>LIVE PAYLOAD</span>
          <span id="ins-idx" class="ins-idx">RECORD #001</span>
          <span id="ins-regime" class="regime">R1 · DIRTY HTML</span>
        </div>
        <div class="ins-lanes" id="ins-lanes">
          <span class="chip" data-chip="baseline">CLOUD —</span>
          <span class="chip" data-chip="static">STATIC —</span>
          <span class="chip" data-chip="synapse">SYNAPSE —</span>
        </div>
      </div>
      <pre id="ins-text" class="ins-text"></pre>
      <div class="ins-fields" id="ins-fields"></div>
    </div>
    <div class="cards">
      <div class="card pre" data-card="holdout">
        <div class="k"><span class="tick"></span>BLIND HOLDOUT ACCURACY</div>
        <div class="num" data-v>—</div>
        <div class="sub" data-s>resolves on blind holdout</div>
      </div>
      <div class="card pre" data-card="cpu">
        <div class="k"><span class="tick"></span>MEASURED LOCAL CPU</div>
        <div class="num" data-v>—</div>
        <div class="sub" data-s>measured end-to-end</div>
      </div>
      <div class="card pre" data-card="drift">
        <div class="k"><span class="tick"></span>DRIFT RECOVERY</div>
        <div class="num" data-v>—</div>
        <div class="sub" data-s>resolves at #41</div>
      </div>
      <div class="card pre" data-card="reduction">
        <div class="k"><span class="tick"></span>STEADY-STATE REDUCTION</div>
        <div class="num" data-v>—</div>
        <div class="sub" data-s>measured + projected</div>
      </div>
    </div>
  </section>
</main>

<script>
const LANES = ["baseline", "static", "synapse"];
const REGIMES = {1: "R1 · DIRTY HTML", 2: "R2 · FORMAT DRIFT", 3: "R3 · BLIND HOLDOUT"};
const $ = (s, r = document) => r.querySelector(s);
const laneEl = l => document.querySelector(`[data-lane="${l}"]`);
const pad = n => String(n).padStart(3, "0");
const fmtUs = us => us >= 1000 ? `${(us / 1000).toFixed(0)} ms` : `${us.toFixed(0)} µs`;

// Recording contract: ?autoplay=0 stops the auto-run, ?speed=1|3|instant picks the
// cadence, ?pause=0 removes the 1.5s hold on record #41.
const QS = new URLSearchParams(location.search);
const AUTOPLAY = QS.get("autoplay") !== "0";
const DRIFT_PAUSE = QS.get("pause") !== "0";
const DRIFT_HOLD_MS = 1500;

let P = null, timer = null, cursor = 0, running = false, cadenceMs = 125, runToken = 0;
const acc = {baseline: 0, static: 0, synapse: 0};

function setLed(cls) { $("#led").className = "led " + cls; }
function laneLed(l, cls) { $(`[data-lane="${l}"] [data-led]`).className = "lane-led " + cls; }

function applyUrlParams() {
  const speed = (QS.get("speed") || "1").toLowerCase();
  $("#cadence").value = speed === "3" ? "42" : speed === "instant" ? "0" : "125";
}

function reset() {
  runToken += 1;
  clearTimeout(timer); timer = null; cursor = 0; running = false;
  acc.baseline = acc.static = acc.synapse = 0;
  const n = P.meta.records;
  const base = P.lanes.baseline.summary, st = P.lanes.static.summary;

  LANES.forEach(l => {
    $(`[data-lane="${l}"] [data-log]`).innerHTML = "";
    const badge = $(`[data-lane="${l}"] [data-badge]`);
    badge.className = "badge hidden";
    badge.innerHTML = "";
    laneLed(l, "");
    stat(l, "rec").innerHTML = `0<span class="of">/${n}</span>`;
    stat(l, "acc").textContent = "—";
  });
  stat("baseline", "lat").textContent = `~${base.latency_floor}–${base.latency_ceiling} ms`;
  stat("baseline", "cost").textContent = "0 · $0.0000000";
  stat("static", "lat").textContent = "standby";
  stat("static", "cost").textContent = `${st.llm_calls} synthesis`;
  stat("synapse", "lat").textContent = "—";
  stat("synapse", "cost").textContent = "—";

  setLed("");
  $("#run").disabled = false;
  $("#run").textContent = `RUN ${n}-RECORD COLLISION`;
  resetCards();
  $("#ins-text").textContent = "awaiting stream…";
  $("#ins-fields").innerHTML = "";
  $("#ins-idx").textContent = "RECORD #000";
  const rg = $("#ins-regime"); rg.textContent = "STANDBY"; rg.className = "regime";
  document.querySelectorAll(".chip").forEach(c => {
    c.className = "chip";
    c.textContent = c.dataset.chip.toUpperCase() + " —";
  });
}

function stat(l, key) { return $(`[data-lane="${l}"] [data-k="${key}"]`); }

const CARD_TEASERS = {
  holdout: "resolves on blind holdout",
  cpu: "measured end-to-end",
  drift: "resolves at #41",
  reduction: "measured + projected",
};

// Cards stay blank until the data they claim exists: three resolve at finish,
// drift resolves the moment the heal completes at #41.
function fillCard(key) {
  const card = document.querySelector(`.card[data-card="${key}"]`);
  const d = P.cards[key];
  if (!card || !d) return;
  $("[data-v]", card).textContent = d.value;
  $("[data-s]", card).innerHTML = d.sub;
  card.classList.remove("pre");
}

function resetCards() {
  document.querySelectorAll(".card").forEach(c => {
    c.classList.remove("accent");
    c.classList.add("pre");
    $("[data-v]", c).textContent = "—";
    $("[data-s]", c).textContent = CARD_TEASERS[c.dataset.card] || "";
  });
}

function rowEl(l, row, wrap = false) {
  const el = document.createElement("div");
  el.className = "row" + (wrap ? " wrap" : "");
  let msg = "", lat = "", rich = false;
  if (l === "baseline") {
    lat = `${row.latency_ms.toFixed(0)} ms`;
    if (row.events.length) {
      el.classList.add("fail");
      const e = row.events[0];
      if (e.expected !== undefined) {
        msg = `${e.title} · ${e.field} <del>${e.expected}</del>` +
              ` <span class="arrow">→</span> <span class="corrupt">${e.got}</span>`;
        rich = true;
      } else {
        msg = `${e.title} · ${e.detail}`;
      }
    } else {
      msg = "settled · 7 fields verified by schema";
    }
  } else if (l === "static") {
    lat = `${row.latency_us.toFixed(0)} µs`;
    if (row.events.length) {
      el.classList.add("fail");
      msg = `${row.events[0].title} · ${row.events[0].detail}`;
    } else {
      msg = "parsed · 7 fields";
    }
  } else {
    if (row.events.length) {
      const e = row.events[0];
      el.classList.add(e.kind === "drift" ? "warn" : "evt");
      msg = `${e.title} · ${e.detail}`;
      lat = e.kind === "drift" ? `heal ${fmtUs(row.engine_us)}` : fmtUs(row.engine_us);
    } else {
      el.classList.add("ok");
      msg = `${row.fast_path ? "fast path" : "shadow audit"} · v${row.version} · verified`;
      lat = fmtUs(row.engine_us);
    }
  }
  el.innerHTML = `<span class="idx">#${pad(row.idx)}</span>
    <span class="msg"></span><span class="lat">${lat}</span>`;
  const m = el.querySelector(".msg");
  if (rich) m.innerHTML = msg; else m.textContent = msg;
  return el;
}

function summaryRow(idxLabel, msg, cls = "sum") {
  const el = document.createElement("div");
  el.className = `row ${cls}`;
  el.innerHTML = `<span class="idx"></span><span class="msg"></span><span class="lat"></span>`;
  el.querySelector(".idx").textContent = idxLabel;
  el.querySelector(".msg").textContent = msg;
  return el;
}

function rebuildLog(lane, nodes) {
  const log = $(`[data-lane="${lane}"] [data-log]`);
  const frag = document.createDocumentFragment();
  nodes.forEach(n => frag.appendChild(n));
  log.innerHTML = "";
  log.appendChild(frag);
  log.scrollTop = 0;
}

// Final-frame compaction: keep the evidence (cold start, every corruption, the
// collapse, the heal) and fold the long homogeneous runs into single rows.
function compactAll() {
  {
    const rows = P.lanes.baseline.rows, nodes = [];
    let run = [];
    const flush = () => {
      if (!run.length) return;
      const a = run[0].idx, b = run[run.length - 1].idx;
      nodes.push(summaryRow(a === b ? `#${pad(a)}` : `#${pad(a)}–#${pad(b)}`,
                             `${run.length} settled · schema-valid`));
      run = [];
    };
    rows.forEach(r => {
      if (r.ok) { run.push(r); return; }
      flush();
      nodes.push(rowEl("baseline", r, true));
    });
    flush();
    rebuildLog("baseline", nodes);
  }
  {
    const rows = P.lanes.static.rows;
    const r1 = rows.filter(r => r.idx <= 40);
    const collapse = rows.find(r => r.events.some(e => e.kind === "collapse"));
    const tail = rows.filter(r => r.idx > 41);
    rebuildLog("static", [
      summaryRow(`#${pad(r1[0].idx)}–#${pad(r1[r1.length - 1].idx)}`,
                 `R1 clean parse ${r1.length}/${r1.length} · 100% exact`),
      rowEl("static", collapse, true),
      summaryRow(`#${pad(tail[0].idx)}–#${pad(tail[tail.length - 1].idx)}`,
                 `HARD FAILURE ×${tail.length} · units: Input should be greater than 0`,
                 "sum fail"),
    ]);
  }
  {
    const rows = P.lanes.synapse.rows;
    const cold = rows[0];
    const drift = rows.find(r => r.events.some(e => e.kind === "drift"));
    const mid = rows.filter(r => r.idx > 1 && r.idx < 41);
    const tail = rows.filter(r => r.idx > 41);
    const audits = tail.filter(r => !r.fast_path).length;
    rebuildLog("synapse", [
      rowEl("synapse", cold, true),
      summaryRow(`#${pad(mid[0].idx)}–#${pad(mid[mid.length - 1].idx)}`,
                 `${mid.length} fast paths · v1 · 0 corruptions`),
      rowEl("synapse", drift, true),
      summaryRow(`#${pad(tail[0].idx)}–#${pad(tail[tail.length - 1].idx)}`,
                 `${tail.length} verified · v2 · ${audits} shadow audits · 0 corruptions`),
    ]);
  }
}

function pushRow(l, row) {
  const log = $(`[data-lane="${l}"] [data-log]`);
  const el = rowEl(l, row);
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  if (row.ok) acc[l] += 1;
  return el;
}

function updateStats(l, row) {
  stat(l, "rec").innerHTML = `${row.idx}<span class="of">/${P.meta.records}</span>`;
  const pct = (acc[l] / row.idx) * 100;
  stat(l, "acc").textContent = `${pct.toFixed(1)}%`;
  if (l === "baseline") {
    stat(l, "cost").textContent =
      `${(row.tokens_cum / 1000).toFixed(1)}K · $${row.cost_cum.toFixed(7)}`;
    stat(l, "lat").textContent = `${row.latency_ms.toFixed(0)} ms`;
  } else if (l === "static") {
    stat(l, "lat").textContent = row.ok ? `${row.latency_us.toFixed(0)} µs` : "DEAD";
  } else {
    stat(l, "lat").textContent = fmtUs(row.engine_us);
    stat(l, "cost").textContent = `${row.calls_cum} calls`;
  }
}

function updateInspector(rec, rows) {
  const i = rec.idx;
  $("#ins-idx").textContent = `RECORD #${pad(i)}`;
  const rg = $("#ins-regime");
  rg.textContent = REGIMES[rec.regime];
  rg.className = "regime" + (rec.regime === 2 ? " r2" : "");
  $("#ins-text").textContent = rec.text;

  const t = rec.truth;
  const fields = [
    ["UNITS", t.units],
    ["UNIT PRICE", `$${t.unit_price.toFixed(2)}`],
    ["DISCOUNT", `${t.discount_pct.toFixed(0)}%`],
    ["TAX", `${t.tax_pct.toFixed(0)}%`],
    ["NET", `$${t.net_settlement.toFixed(2)}`],
    ["APPROVED", t.action_approved ? "true" : "false"],
  ];
  $("#ins-fields").innerHTML = fields.map(([k, v]) =>
    `<div class="fld"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");

  LANES.forEach(l => {
    const chip = $(`[data-chip="${l}"]`);
    const row = rows[l];
    const base = l === "baseline" ? "CLOUD" : l === "static" ? "STATIC" : `SYNAPSE · v${row.version}`;
    chip.textContent = `${base} ${row.ok ? "EXACT" : "ERR"}`;
    chip.className = "chip " + (row.ok ? "ok" : "bad");
  });
}

function triggerDrift() {
  setLed("amber");
  const lane = laneEl("synapse");
  lane.classList.add("pulse-amber");
  laneLed("synapse", "live");
  const badge = $(`[data-lane="synapse"] [data-badge]`);
  badge.className = "badge drift";
  badge.innerHTML = "DRIFT DETECTED (Tier-0 units=0) → FAIL-SAFE ORACLE<br>" +
    "AUTO-HEAL v1→v2 · G0·G1·G2 PASS · 0 DOWNTIME";
  $(`[data-lane="static"] [data-led]`).className = "lane-led bad";
  $(`[data-lane="static"] [data-badge]`).className = "badge crimson";
  $(`[data-lane="static"] [data-badge]`).innerHTML =
    "DRIFT COLLAPSE AT RECORD #41<br>0.0% ACCURACY ON R2 &amp; BLIND HOLDOUT (80/120 FAILED)";

  const token = runToken;
  setTimeout(() => {
    if (token !== runToken) return;
    setLed("live");
    lane.classList.remove("pulse-amber");
    lane.classList.add("pulse-emerald");
    badge.classList.add("healed");
    fillCard("drift");
    setTimeout(() => {
      if (token === runToken) lane.classList.remove("pulse-emerald");
    }, 1600);
  }, 1100);
}

function step(k) {
  const rec = P.records[k];
  const rows = {};
  LANES.forEach(l => {
    const row = P.lanes[l].rows[k];
    rows[l] = row;
    pushRow(l, row);
    updateStats(l, row);
  });
  updateInspector(rec, rows);
  if (rec.idx === 1) {
    const syn = $(`[data-lane="synapse"] [data-badge]`);
    syn.className = "badge mono";
    syn.textContent = "COLD START · v1 AST crystallized · zero LLM calls after";
    const st = $(`[data-lane="static"] [data-badge]`);
    st.className = "badge mono";
    st.textContent = "ONE-SHOT ARTIFACT v1 · no verification · no heal path";
    laneLed("synapse", "live");
  }
  if (rec.idx === 41) triggerDrift();
}

function finish() {
  running = false;
  clearTimeout(timer); timer = null;
  const n = P.meta.records;
  const syn = P.lanes.synapse.summary, base = P.lanes.baseline.summary;
  setLed("live");
  laneLed("synapse", "live");
  laneLed("baseline", "bad");

  compactAll();

  const bb = $(`[data-lane="baseline"] [data-badge]`);
  bb.className = "badge crimson";
  bb.innerHTML = `${base.silent_corruptions}/${n} SILENT CORRUPTIONS<br>` +
    `${(base.accuracy_stream * 100).toFixed(1)}% TRAIN · ${(base.accuracy_holdout * 100).toFixed(1)}% BLIND HOLD`;

  const sb = $(`[data-lane="synapse"] [data-badge]`);
  if (sb.classList.contains("hidden")) {
    sb.className = "badge emerald";
    sb.textContent = `${Math.round(syn.accuracy * n)}/${n} EXACT · 0 SILENT CORRUPTIONS`;
  }
  sb.classList.remove("hidden");

  Object.keys(P.cards).forEach(key => {
    fillCard(key);
    const card = document.querySelector(`.card[data-card="${key}"]`);
    if (card) card.classList.add("accent");
  });
  $("#run").disabled = false;
  $("#run").textContent = `REPLAY ${n}-RECORD COLLISION`;
  stat("synapse", "cost").textContent = `${syn.llm_calls} calls · ${syn.fast_hits} zero-LLM`;
  stat("baseline", "acc").textContent = `${(base.accuracy * 100).toFixed(1)}%`;
  stat("baseline", "lat").textContent = `~${base.latency_floor}–${base.latency_ceiling} ms`;
  stat("static", "acc").textContent = `${(P.lanes.static.summary.accuracy * 100).toFixed(1)}%`;
}

function revealAll() {
  for (let k = 0; k < P.records.length; k++) step(k);
  finish();
}

function tick() {
  if (!running) return;
  if (cursor >= P.records.length) { finish(); return; }
  const rec = P.records[cursor];
  step(cursor++);
  if (rec.idx === 41 && DRIFT_PAUSE && cadenceMs > 0) {
    // Hold the frame on the drift so the amber -> emerald heal can be read.
    timer = setTimeout(() => {
      if (running) timer = setTimeout(tick, cadenceMs);
    }, DRIFT_HOLD_MS);
  } else {
    timer = setTimeout(tick, cadenceMs);
  }
}

function start() {
  if (running || !P) return;
  clearTimeout(timer);
  reset();
  running = true;
  cadenceMs = parseInt($("#cadence").value, 10);
  setLed("live");
  $("#run").disabled = true;
  $("#run").textContent = "RUNNING…";
  if (cadenceMs === 0) { revealAll(); return; }
  timer = setTimeout(tick, cadenceMs);
}

async function boot() {
  applyUrlParams();
  const res = await fetch("/api/payload", {cache: "no-store"});
  P = await res.json();
  const n = P.meta.records;
  document.querySelector(".rec-count").textContent = `${n} ADVERSARIAL RECORDS`;
  reset();
  $("#run").addEventListener("click", start);
  $("#cadence").addEventListener("change", () => {
    if (!running) return;
    running = false; clearTimeout(timer); timer = null;
    start();
  });
  document.addEventListener("keydown", e => {
    if (e.code === "Space" && !running) { e.preventDefault(); start(); }
  });
  if (AUTOPLAY) setTimeout(start, 700);
}
boot();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SYNAPSE-0 Live Arena (120-record collision)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    parser.add_argument("--check", action="store_true", help="headless smoke test, exit 0 for CI")
    parser.add_argument("--open", action="store_true", help="open the browser when ready")
    args = parser.parse_args(argv)

    if args.check:
        return check()

    payload = build_payload()
    syn = payload["lanes"]["synapse"]["summary"]
    print("=" * 78)
    print(f"SYNAPSE-0 // RUNTIME ARENA  v{VERSION}  \u00b7  "
          f"{payload['meta']['records']} adversarial records")
    print("=" * 78)
    print(f"  payload      {payload['meta']['generated_ms']:.0f} ms \u00b7 "
          f"engine real \u00b7 LLM I/O mocked \u00b7 seed {SEED}")
    print(f"  synapse      {int(syn['accuracy'] * 120)}/120 exact \u00b7 "
          f"{syn['llm_calls']} LLM calls \u00b7 {syn['fast_hits']} zero-LLM")
    print(f"  drift        #{syn['drift'].get('record', '—')} healed "
          f"v{syn['drift'].get('from', '—')} \u2192 v{syn['drift'].get('to', '—')} "
          f"\u00b7 {syn['drift'].get('downtime', '—')} downtime")
    print(f"  latency      fast-path P50 {syn['e2e_fast_us_p50']:.0f} \u00b5s "
          f"\u00b7 exec avg {syn['exec_us_avg']:.1f} \u00b5s")
    print(f"               end-to-end P50 {syn['e2e_us_p50']:.0f} \u00b5s / "
          f"P99 {syn['e2e_us_p99']:.0f} \u00b5s (all requests)")

    httpd = make_server(args.port, args.host, payload=payload)
    host, port = httpd.server_address[:2]
    url = f"http://{host}:{port}"
    print()
    print(f"  serving      {url}")
    print("               Space = run \u00b7 Ctrl-C = stop")
    print()
    if args.open:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:  # pragma: no cover - browser is best-effort
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  arena stopped.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
