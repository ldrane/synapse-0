"""SYNAPSE-0 live-evaluation corpus.

Three domains, 150 records each, generated deterministically from a fixed seed.
Every label is derived from the values actually rendered into the text, and every
record is self-checked: the expected answer validates against the domain schema
and every non-zero, non-derived number in it occurs in the text (the same
provenance contract the engine enforces).

Regimes per domain, in stream order:
  train    records   1-90   formats seen first (several phrasings of one layout)
  drift    records  91-120  a different layout replaces it mid-stream
  holdout  records 121-150  layouts that never appear in train or drift

One real-world domain sits beside them: `ssh_auth`, 150 real OpenSSH lines from Loghub with labels
taken from the dataset (see build_ssh_auth.py and LOGHUB_LICENSE.txt). It is not generated.

No parser was written alongside this corpus. Regenerate and diff to audit:
    python -m benchmarks.eval_corpus.domains && git diff benchmarks/eval_corpus
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import ClassVar

from pydantic import BaseModel, Field

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261204
N_TRAIN, N_DRIFT, N_HOLDOUT = 90, 30, 30


# --- schemas -------------------------------------------------------------------

class AccessLog(BaseModel):
    method: str = Field(description="HTTP method, uppercase")
    path: str = Field(description="request path, starting with /")
    status_code: int = Field(ge=100, le=599, description="HTTP status code")
    latency_ms: float = Field(ge=0, description="response latency in milliseconds")
    is_error: bool = Field(description="true when status_code >= 500")
    DERIVED_FIELDS: ClassVar[tuple] = ("is_error",)

    @classmethod
    def derive(cls, data: dict) -> dict:
        if "status_code" in data:
            data["is_error"] = int(data["status_code"]) >= 500
        return data


class PaymentNotice(BaseModel):
    invoice_id: str = Field(description="invoice identifier, e.g. INV-1234")
    amount: float = Field(gt=0, description="amount due, without currency")
    currency: str = Field(description="ISO currency code, uppercase")
    due_days: int = Field(ge=0, description="days until due; 0 when due now")
    paid: bool = Field(description="true when the invoice is already paid")


class Shipment(BaseModel):
    order_id: str = Field(description="order identifier, e.g. ORD-55121")
    items: int = Field(gt=0, description="number of items in the shipment")
    weight_kg: float = Field(gt=0, description="total weight in kilograms")
    express: bool = Field(description="true for express delivery")
    destination: str = Field(description="destination country code, 2 uppercase letters")


class SshAuth(BaseModel):
    day: int = Field(ge=1, le=31, description="day of the month")
    time: str = Field(description="time of day, HH:MM:SS")
    pid: int = Field(gt=0, description="sshd process id, the number in sshd[...]")
    source_ip: str = Field(description="IPv4 address of the remote host")
    failed_auth: bool = Field(description="true when the line reports a failed authentication attempt "
                                          "(a failed password or a PAM authentication failure)")


SCHEMAS = {"access_log": AccessLog, "payment_notice": PaymentNotice, "shipment": Shipment, "ssh_auth": SshAuth}

# Real-world domains: records come from a public dataset (built by their own script), never generated.
# They are not part of the default 450-record synthetic run; select them with --domains.
REAL_DOMAINS = ("ssh_auth",)


# --- value samplers --------------------------------------------------------------

def _num(r: random.Random, lo: int, hi: int, decimals: int) -> float:
    v = round(r.uniform(lo, hi), decimals)
    return v if decimals else float(int(v))


def _fmt(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}"


def _access_values(r):
    method = r.choice(["GET", "POST", "PUT", "DELETE", "PATCH"])
    path = "/" + "/".join(r.choice(["api", "v2", "users", "orders", "cart", "auth", "items", "health"])
                          for _ in range(r.randint(1, 3)))
    status = r.choice([200, 200, 201, 204, 301, 400, 401, 404, 429, 500, 502, 503])
    latency = float(r.randint(2, 2400))
    return {"method": method, "path": path, "status_code": status, "latency_ms": latency,
            "is_error": status >= 500}


def _payment_values(r):
    return {"invoice_id": f"INV-{r.randint(1000, 99999)}", "amount": _num(r, 12, 9800, 2),
            "currency": r.choice(["USD", "EUR", "GBP", "PEN", "MXN"]),
            "due_days": r.choice([0, 7, 14, 15, 30, 45, 60, 90]), "paid": r.random() < 0.3}


def _shipment_values(r):
    return {"order_id": f"ORD-{r.randint(10000, 99999)}", "items": r.randint(1, 48),
            "weight_kg": _num(r, 1, 950, 1), "express": r.random() < 0.35,
            "destination": r.choice(["US", "PE", "MX", "DE", "JP", "BR", "ES", "CA"])}


# --- renderers: (format_id, function(values, rng) -> text) -------------------------

def _al_train(v, r):
    lat = int(v["latency_ms"])
    variants = [
        f'{v["method"]} {v["path"]} {v["status_code"]} {lat}ms',
        f'[access] {v["method"]} {v["path"]} -> {v["status_code"]} in {lat}ms',
        f'{v["method"]} {v["path"]} HTTP/1.1 {v["status_code"]} {lat}ms',
    ]
    return r.choice(variants)


def _al_drift(v, r):
    return json.dumps({"verb": v["method"], "route": v["path"], "code": v["status_code"],
                       "took_ms": int(v["latency_ms"])})


def _al_holdout(v, r):
    lat = int(v["latency_ms"])
    if r.random() < 0.5:
        return f'method={v["method"]} path={v["path"]} status={v["status_code"]} latency={lat}ms'
    return f'{lat}ms | {v["status_code"]} | {v["method"]} {v["path"]}'


def _pn_train(v, r):
    amt = _fmt(v["amount"], 2)
    due = "due now" if v["due_days"] == 0 else f'due in {v["due_days"]} days'
    status = "paid" if v["paid"] else "unpaid"
    return r.choice([
        f'Invoice {v["invoice_id"]}: {v["currency"]} {amt} {due}. Status: {status}.',
        f'Invoice {v["invoice_id"]} for {v["currency"]} {amt}, {due} (status: {status})',
    ])


def _pn_drift(v, r):
    amt = _fmt(v["amount"], 2)
    terms = "immediately" if v["due_days"] == 0 else f'within {v["due_days"]} days'
    state = "We have received your payment, thank you." if v["paid"] else "Payment is still outstanding."
    return (f'Dear customer, please note that {v["invoice_id"]} totals {amt} {v["currency"]} '
            f'and must be settled {terms}. {state}')


def _pn_holdout(v, r):
    amt = _fmt(v["amount"], 2)
    terms = "due on receipt" if v["due_days"] == 0 else f'net {v["due_days"]}'
    return f'{v["invoice_id"]} | {amt} {v["currency"]} | {terms} | {"PAID" if v["paid"] else "OPEN"}'


def _sh_train(v, r):
    w = _fmt(v["weight_kg"], 1)
    svc = "express" if v["express"] else "standard"
    return r.choice([
        f'Order {v["order_id"]}: {v["items"]} items, {w} kg, {svc} shipping to {v["destination"]}.',
        f'Order {v["order_id"]} ships {v["items"]} items ({w} kg) via {svc} to {v["destination"]}',
    ])


def _sh_drift(v, r):
    w = _fmt(v["weight_kg"], 1)
    return (f'<shipment id="{v["order_id"]}"><qty>{v["items"]}</qty><kg>{w}</kg>'
            f'<service>{"EXP" if v["express"] else "STD"}</service><to>{v["destination"]}</to></shipment>')


def _sh_holdout(v, r):
    w = _fmt(v["weight_kg"], 1)
    if r.random() < 0.5:
        return (f'{v["destination"]} <- {v["order_id"]}: {v["items"]} pcs / {w}kg'
                f'{" / PRIORITY" if v["express"] else ""}')
    return f'order_id,items,weight_kg,express,dest\n{v["order_id"]},{v["items"]},{w},{str(v["express"]).lower()},{v["destination"]}'


DOMAINS = {
    "access_log": (_access_values, {"train": ("nginx_variants", _al_train), "drift": ("json_line", _al_drift),
                                    "holdout": ("kv_or_pipe", _al_holdout)}),
    "payment_notice": (_payment_values, {"train": ("invoice_line", _pn_train), "drift": ("email_prose", _pn_drift),
                                         "holdout": ("pipe_table", _pn_holdout)}),
    "shipment": (_shipment_values, {"train": ("order_sentence", _sh_train), "drift": ("xml_tag", _sh_drift),
                                    "holdout": ("arrow_or_csv", _sh_holdout)}),
}
TASK_DESCRIPTIONS = {
    "access_log": "Extract method, path, status code and latency from an HTTP access log entry.",
    "payment_notice": "Extract invoice id, amount, currency, days until due and paid status from a payment notice.",
    "shipment": "Extract order id, item count, weight, express flag and destination from a shipment notice.",
    "ssh_auth": "Extract the day of month, time, sshd process id, remote IPv4 address and whether the line "
                "reports a failed authentication from an OpenSSH log line.",
}


def generate(domain: str) -> list[dict]:
    sampler, renderers = DOMAINS[domain]
    r = random.Random(f"{SEED}-{domain}")
    out = []
    plan = [("train", N_TRAIN), ("drift", N_DRIFT), ("holdout", N_HOLDOUT)]
    idx = 0
    for regime, n in plan:
        fmt, render = renderers[regime]
        for _ in range(n):
            idx += 1
            values = sampler(r)
            out.append({"idx": idx, "regime": regime, "format": fmt, "text": render(values, r), "expected": values})
    return out


def check_record(domain: str, rec: dict) -> list[str]:
    """Self-check used by the generator and by the acceptance tests."""
    from core import auditor
    schema = SCHEMAS[domain]
    errs = []
    try:
        out = schema(**rec["expected"])
    except Exception as e:
        return [f"schema: {e}"]
    derived = set(getattr(schema, "DERIVED_FIELDS", ()) or ())
    numeric = [n for n, f in schema.model_fields.items()
               if isinstance(f.annotation, type) and issubclass(f.annotation, (int, float))
               and not issubclass(f.annotation, bool) and n not in derived]
    errs += auditor.check_occurrence(rec["text"], out, fields=numeric)
    for n, f in schema.model_fields.items():
        if f.annotation is str and str(rec["expected"][n]) not in rec["text"]:
            errs.append(f"{n}={rec['expected'][n]!r} not in text")
    return errs


def path_for(domain: str) -> pathlib.Path:
    return HERE / f"{domain}.jsonl"


def load(domain: str) -> list[dict]:
    return [json.loads(line) for line in path_for(domain).read_text(encoding="utf-8").splitlines() if line]


def write_all() -> dict:
    counts = {}
    for d in DOMAINS:
        recs = generate(d)
        bad = [(rec["idx"], e) for rec in recs for e in check_record(d, rec)]
        if bad:
            raise SystemExit(f"{d}: self-check failed: {bad[:5]}")
        path_for(d).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in recs), encoding="utf-8")
        counts[d] = len(recs)
    return counts


if __name__ == "__main__":
    print(write_all())
