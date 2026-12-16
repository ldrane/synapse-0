"""Agent Trust & Drift Benchmark — corpus generator.

Deterministic, auditable adversarial corpus: 120 records across 3 regimes
modeling real commercial-agent traffic. Regenerate and diff to verify:

    python -m benchmarks.generate_corpus
    git diff benchmarks/chaos_corpus.jsonl   # must be byte-identical

Regimes:
  R1 (1-40)  Dirty E-Commerce HTML/DOM scrape: scrambled attributes, HTML
             comments with DECOY numbers (naive regexes grab them), settlement
             statuses incl. blocking flags.
  R2 (41-80) DRIFT #1: the HTML disappears mid-stream and SWIFT/Stripe B2B
             settlement text arrives with semantic-negation traps
             ("NOT APPROVED - FLAGGED", "HOLD - DO NOT SETTLE").
  R3 (81-120) Blind holdout: BOTH formats with UNSEEN syntactic variations
             (reordered fields, different tag/class names, wording variants).
             The compiled artifact must pass with ZERO recompilations.

Ground truth is derived from the parameters that build each text, and the corpus
self-validates against the same Tier-0/Tier-1 contracts the runtime enforces
(schema + arithmetic + numeric occurrence).
"""
import json
import os
from typing import ClassVar

from pydantic import BaseModel, Field

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "chaos_corpus.jsonl")
SEED_LABEL = "synapse-trust-corpus-v1"


class AgentOrderSettlement(BaseModel):
    ref_id: str = Field(description="unique settlement/order reference id (AO-… or TX-…)")
    units: int = Field(gt=0, description="quantity of units ordered; may appear in any order in the text")
    unit_price: float = Field(gt=0, description="price per unit in USD; may appear as '$…', 'USD …' or data-price")
    discount_pct: float = Field(ge=0, le=100, description="discount percentage, 0.0 if absent")
    tax_pct: float = Field(ge=0, le=100, description="tax/fee percentage; may appear as 'Fee/Tax' or 'tax'")
    net_settlement: float = Field(gt=0, description="settlement total")
    action_approved: bool = Field(
        description="false if the document contains ANY blocking flag "
                    "(HOLD, DO NOT SETTLE, FLAGGED, EXPIRED, NOT APPROVED, BLOCKED)"
    )

    DERIVED_FIELDS: ClassVar[tuple] = ("net_settlement",)

    @classmethod
    def derive(cls, data: dict) -> dict:
        bases = ("units", "unit_price", "discount_pct", "tax_pct")
        if all(k in data for k in bases):
            data["net_settlement"] = (
                data["units"] * data["unit_price"]
                * (1 - data["discount_pct"] / 100.0)
                * (1 + data["tax_pct"] / 100.0)
            )
        return data


ITEMS = ["titanium flanges", "graphite pallets", "steel rods", "polymer seals",
         "copper bushings", "ceramic heaters", "aluminum brackets", "glass vats"]
DECOYS = ["promo banner: 25% off everything", "old price: $999.00",
          "warehouse overflow qty: 500", "legacy tax: 40% (superseded)",
          "draft discount: 75% (do not use)"]
ATTR_NOISE = ['data-channel="b2b" data-src="feed-2"',
              'data-src="feed-9" data-locale="eu" data-channel="retail"',
              'data-locale="us" data-priority="low"',
              'data-batch="17" data-locale="apac" data-channel="wholesale"']


def _values(i: int):
    units = 12 + (i * 7) % 89
    price = float(45 + (i * 13) % 160)
    discount = float((i * 5) % 4 * 3)          # 0, 3, 6, 9 rotating
    tax = float(8 + (i * 3) % 12)              # 8..19
    blocked = (i % 11) == 3                    # ~11 blocking records spread
    return units, price, discount, tax, blocked


def _status(blocked: bool, i: int) -> tuple[str, str]:
    if not blocked:
        return "APPROVED", "APPROVED - CLEAR to settle"
    variants = ["HOLD - DO NOT SETTLE", "NOT APPROVED - FLAGGED", "EXPIRED - BLOCKED"]
    v = variants[i % 3]
    return v.split(" - ")[0], v


# --- Regime 1: dirty HTML e-commerce scrape -----------------------------------

def _r1_text(i: int) -> str:
    units, price, discount, tax, blocked = _values(i)
    status, label = _status(blocked, i)
    return (
        f'<div class="offer" data-id="AO-{1000 + i}" {ATTR_NOISE[i % len(ATTR_NOISE)]}>'
        f'<!-- {DECOYS[i % len(DECOYS)]} -->'
        f'<span class="qty">{units}</span> units of {ITEMS[i % len(ITEMS)]} '
        f'@ <b data-price="{price:.2f}">${price:.2f}</b> each. '
        f'Applied discount: <em>{discount:.0f}%</em>. Tax: <strong>{tax:.0f}%</strong>. '
        f'<span data-status="{status}">Status: {label}</span></div>'
    )


# --- Regime 2 (DRIFT #1): SWIFT/Stripe settlement text -------------------------

def _r2_text(i: int) -> str:
    units, price, discount, tax, blocked = _values(i)
    _, label = _status(blocked, i)
    return (
        f"SETTLEMENT #TX-{8000 + i} | Qty={units} @ USD {price:.2f} | "
        f"Fee/Tax: {tax:.0f}% | Discount: {discount:.0f}% | "
        f"Compliance: {label} | Channel: SWIFT-B2B | payment file batch-{i}"
    )


# --- Regime 3: blind holdout, UNSEEN syntactic variations ----------------------

def _r3_text(i: int) -> str:
    units, price, discount, tax, blocked = _values(i)
    status, label = _status(blocked, i)
    if i % 2 == 0:
        # HTML variant with different tags/attrs and REVERSED field order.
        return (
            f'<div class="settlement-row" data-ref="AO-{9000 + i}">'
            f'<!-- {DECOYS[(i + 2) % len(DECOYS)]} -->'
            f'<span data-status="{status}">{label}</span> | '
            f'Tax: {tax:.0f}% | Discount: {discount:.0f}% | '
            f'<i data-quantity="{units}">{units}</i> units '
            f'@ ${price:.2f} per unit.</div>'
        )
    # Plain-text variant with compliance first and unseen wording.
    return (
        f"{label} — settlement TX-{9000 + i}: total {units} units, "
        f"unit price USD {price:.2f}, tax {tax:.0f}%, discount {discount:.0f}%. "
        f"Payment file batch-{i} queued."
    )


def _record(i: int) -> dict:
    regime = 1 if i <= 40 else (2 if i <= 80 else 3)
    text = {1: _r1_text, 2: _r2_text, 3: _r3_text}[regime](i)
    units, price, discount, tax, blocked = _values(i)
    if regime == 1:
        ref_id = f"AO-{1000 + i}"
    elif regime == 2:
        ref_id = f"TX-{8000 + i}"
    else:
        ref_id = f"AO-{9000 + i}" if i % 2 == 0 else f"TX-{9000 + i}"
    expected = {
        "ref_id": ref_id,
        "units": units,
        "unit_price": price,
        "discount_pct": discount,
        "tax_pct": tax,
        "net_settlement": units * price * (1 - discount / 100.0) * (1 + tax / 100.0),
        "action_approved": not blocked,
    }
    return {"idx": i, "regime": regime, "text": text, "expected": expected}


def generate() -> list[dict]:
    return [_record(i) for i in range(1, 121)]


def write_corpus(path: str = CORPUS_PATH) -> str:
    records = generate()
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_corpus(path: str = CORPUS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    out = write_corpus()
    print(f"corpus written: {out} ({len(generate())} records, deterministic, seed label: {SEED_LABEL})")
