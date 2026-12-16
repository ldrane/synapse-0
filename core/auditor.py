"""SYNAPSE-0 auditor: two levels of semantic truth.

Tier-1 (deterministic, µs, hot path): provenance contract — every extracted
number must exist as a standalone numeric token in the raw text, and every
plain text field must occur as a whole word. Catches silent truncation
(extracting 4 when the text says 40) and invented text (destination 'TY' out
of 'PRIORITY') that type checks cannot see. The arithmetic contract lives in
the task schema (Tier-0).

Tier-2 (statistical, off-critical-path): shadow_audit — samples traffic and
asks an LLM oracle to extract ground truth as pure JSON (extraction, never
code synthesis). Field-by-field diff against the fast-path result.

Fail-open by design: an absent or invalid oracle answer is "not audited",
not a divergence. It is also never clean evidence: `on_unavailable` lets the
caller stop counting it as such. This lane is statistical; the hard
guarantees are Tier-0 (the task schema) and Tier-1 (provenance).
"""
import math
import random
import re


def _occurs(value: float, raw_text: str) -> bool:
    """True if `value` appears as a standalone numeric token in raw_text.
    Numeric boundaries make truncation visible: '4' does NOT occur in '40'
    (the (?<!\\d)/(?!\\d) guards reject it), but '40' does occur in '40'."""
    value = float(value)
    if value == int(value):
        pattern = rf"(?<!\d){int(value)}(?:\.0+)?(?!\d)"
    else:
        literal = repr(value).rstrip("0")
        pattern = rf"(?<!\d){re.escape(literal)}(?:0+)?(?!\d)"
    return re.search(pattern, raw_text) is not None


def check_occurrence(raw_text: str, out, fields: tuple | list) -> list[str]:
    """Tier-1: extracted numbers must appear as tokens in the source text.

    fields: which task-schema fields to check (the engine passes the numeric
    fields it inferred). Zero values are exempt — a 0 usually means legitimate
    field absence and cannot be required to occur in the text. Bools and
    missing attributes are skipped (not numeric tokens).
    """
    violations = []
    for field in fields:
        value = getattr(out, field, None)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value == 0:
            continue  # zero = legitimate absence: cannot demand occurrence
        if not _occurs(value, raw_text):
            violations.append(
                f"{field}={value} does not appear as a numeric token in the raw text"
            )
    return violations


def check_text_occurrence(
    raw_text: str, out, fields: tuple | list, required: tuple | list | set = ()
) -> list[str]:
    """Tier-1 for text: each string field must occur as a whole word.

    Blank values are violations only for `required` fields; non-strings are
    skipped (booleans have no occurrence rule). Alphanumeric boundaries make
    fragments visible: 'TY' does not occur inside 'PRIORITY'."""
    violations = []
    required_set = set(required)
    for field in fields:
        value = getattr(out, field, None)
        if not isinstance(value, str):
            continue
        stripped = value.strip()
        if not stripped:
            if field in required_set:
                violations.append(
                    f"{field} is a required text field but is blank"
                )
            continue
        pattern = rf"(?<![A-Za-z0-9]){re.escape(stripped)}(?![A-Za-z0-9])"
        if re.search(pattern, raw_text, re.IGNORECASE) is None:
            violations.append(
                f"{field}={value!r} does not appear as a whole word in the raw text"
            )
    return violations


def diff_result(fast: dict, truth: dict, ignore_fields: tuple | list | None = None) -> list[str]:
    """Field-by-field semantic diff: bools/ints exact, floats with tolerance.

    ignore_fields: fields excluded from the comparison — derived/computed fields
    carry zero independent signal (Tier-0 guarantees the fast side, derive()
    guarantees the oracle side; their divergence is a mathematical consequence
    of divergences in the base fields)."""
    skip = set(ignore_fields or ())
    reasons = []
    for key, expected in truth.items():
        if key in skip:
            continue
        if key not in fast:
            reasons.append(f"{key}: missing in fast result")
            continue
        got = fast[key]
        if isinstance(expected, bool) or isinstance(got, bool):
            if bool(got) != bool(expected):
                reasons.append(f"{key}: fast={got} vs oracle={expected}")
        elif isinstance(expected, (int, float)) and isinstance(got, (int, float)):
            if not math.isclose(float(got), float(expected), rel_tol=1e-6):
                reasons.append(f"{key}: fast={got} vs oracle={expected}")
        elif got != expected:
            reasons.append(f"{key}: fast={got!r} vs oracle={expected!r}")
    return reasons


def shadow_audit(
    raw_text: str,
    fast_result: dict,
    sample_rate: float = 1.0,
    oracle_fn=None,
    *,
    schema: type,
    occurrence_fields: tuple | list | None = None,
    text_fields: tuple | list | None = None,
    required_text: tuple | list | set = (),
    on_rejected=None,
    on_unavailable=None,
) -> tuple[bool, dict | None, str | None]:
    """Sample traffic and compare the fast result against the LLM oracle.

    schema: the task's BaseModel — the oracle answer is only accepted as
    ground truth when it validates against it (any task schema).

    occurrence_fields / text_fields: when given, the validated oracle answer
    must also pass the Tier-1 numeric and text provenance contracts; an answer
    that fails either is no evidence at all (fail-open, like an invalid answer)
    and `on_rejected()` is called. `required_text` names the text fields that
    may not be blank.

    on_unavailable: called when the oracle raises or its answer fails
    derive/schema, so the caller can stop counting this request as clean
    evidence. The return value stays fail-open: (True, None, None).

    Returns (ok, oracle_result, reason):
      (True, None, None)       -> not sampled / no oracle / invalid oracle (fail-open)
      (True, None, None)       -> sampled and matched
      (False, oracle, reason)  -> semantic divergence confirmed
    """
    if sample_rate <= 0.0 or random.random() >= sample_rate:
        return True, None, None
    oracle = oracle_fn
    if oracle is None:
        return True, None, None
    try:
        oracle_raw = oracle(raw_text)
        # Derived fields are system-computed, never oracle-computed:
        # a derived field failing validation must not silently kill the Tier-2 lane.
        deriver = getattr(schema, "derive", None)
        if callable(deriver):
            oracle_raw = deriver(dict(oracle_raw))
        oracle_model = schema(**oracle_raw)
        oracle_result = oracle_model.model_dump()
    except Exception:
        # Fail-open: an invalid oracle answer is not evidence of divergence, and
        # the caller must not treat this request as a clean audit either.
        if on_unavailable is not None:
            on_unavailable()
        return True, None, None
    numeric = (
        occurrence_fields is not None
        and bool(check_occurrence(raw_text, oracle_model, fields=occurrence_fields))
    )
    text = (
        text_fields is not None
        and bool(
            check_text_occurrence(
                raw_text, oracle_model, fields=text_fields, required=required_text
            )
        )
    )
    if numeric or text:
        # Provenance failure: a hallucinated oracle number/text is not evidence
        # of a parser divergence, so the audit is skipped (fail-open).
        if on_rejected is not None:
            on_rejected()
        return True, None, None
    reasons = diff_result(
        fast_result, oracle_result,
        ignore_fields=getattr(schema, "DERIVED_FIELDS", ()) or (),
    )
    if reasons:
        return False, oracle_result, "; ".join(reasons)
    return True, None, None
