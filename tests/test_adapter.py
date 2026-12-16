"""SynapseClient drop-in adapter tests (offline, mocked engines)."""
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from core import SynapseClient
from core.adapter import _snake_case


class AccessLog(BaseModel):
    status_code: int = Field(ge=100, le=599, description="HTTP status code")
    latency_ms: float = Field(ge=0, description="response latency in milliseconds")
    method: str = Field(description="HTTP method, uppercase")
    is_error: bool = Field(description="true for status >= 500")


class WireTransfer(BaseModel):
    tx_id: str = Field(description="wire transaction identifier")
    amount_usd: float = Field(gt=0, description="transfer amount in USD")
    currency: str = Field(description="3-letter currency code")
    is_high_risk: bool = Field(description="true if flagged or amount >= 10000")


LOG_LINE = "GET /api/users 200 34ms"
LOG_TRUTH = {"status_code": 200, "latency_ms": 34.0, "method": "GET", "is_error": False}
WIRE_LINE = "WIRE TX-1007XY: 850.00 USD from ACME to vendor. Routine processing."
WIRE_TRUTH = {"tx_id": "TX-1007XY", "amount_usd": 850.0, "currency": "USD", "is_high_risk": False}

ACCESS_CODE = r'''import re

def access_log(raw_text: str) -> dict:
    parts = raw_text.split()
    method = parts[0]
    status = int(parts[2])
    lat = re.search(r'(\d+)ms', raw_text)
    return {"status_code": status, "latency_ms": float(lat.group(1)) if lat else 0.0, "method": method, "is_error": status >= 500}
'''

WIRE_CODE = r'''import re

def wire_transfer(raw_text: str) -> dict:
    tx = re.search(r'TX-([A-Z0-9]+)', raw_text)
    amount = re.search(r'(\d+(?:\.\d+)?)\s*USD', raw_text)
    risky = bool(re.search(r'flagged', raw_text, re.IGNORECASE)) or (amount is not None and float(amount.group(1)) >= 10000)
    return {"tx_id": "TX-" + tx.group(1) if tx else "", "amount_usd": float(amount.group(1)) if amount else 0.0, "currency": "USD", "is_high_risk": risky}
'''


class _FakeRawCompletions:
    def __init__(self, state):
        self._state = state

    def create(self, **kwargs):
        self._state["raw_calls"] += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")],
            raw=True,
        )

    def parse(self, **kwargs):
        self._state["raw_calls"] += 1
        return SimpleNamespace(raw_parse=True)


def _fake_raw_client():
    state = {"raw_calls": 0}
    client = SimpleNamespace()
    client.chat = SimpleNamespace(completions=_FakeRawCompletions(state))
    client.embeddings = SimpleNamespace(create=lambda **kw: "EMBEDDING_OK")
    client.state = state
    return client


def _messages(text, system="Extract the structured fields."):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": text})
    return msgs


def _client(tmp_path, raw=None, **kw):
    return SynapseClient(
        raw or _fake_raw_client(),
        root=str(tmp_path),
        synthesizer_fn=lambda t, f=None: ACCESS_CODE,
        oracle_fn=lambda t: dict(LOG_TRUTH),
        **kw,
    )


# ---------------------------------------------------------------------------
# 1. parse() auto-compiles and returns a typed instance
# ---------------------------------------------------------------------------

def test_parse_auto_compiles_and_returns_typed_parsed(tmp_path):
    client = _client(tmp_path)
    resp = client.chat.completions.parse(
        model="llama-3.3-70b-versatile",
        messages=_messages(LOG_LINE),
        response_format=AccessLog,
    )

    parsed = resp.choices[0].message.parsed
    assert isinstance(parsed, AccessLog)          # a real Pydantic instance
    assert parsed.status_code == 200 and parsed.is_error is False
    assert json.loads(resp.choices[0].message.content)["latency_ms"] == 34.0
    assert resp.choices[0].finish_reason == "stop"

    meta = resp.synapse_meta
    assert set(meta) >= {"task", "fast_path", "version", "latency_ms", "tokens_saved"}
    assert meta["version"] == 1
    assert "access_log" in client._engines
    assert client.state["raw_calls"] == 0          # everything was compiled, nothing raw


def test_second_call_reuses_engine_and_hits_fast_path(tmp_path):
    client = _client(tmp_path)
    client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                  response_format=AccessLog)
    engine = client._engines["access_log"]
    engine.sampler_.probability = lambda fp: 0.0   # the sampler decides: no audit

    resp = client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                         response_format=AccessLog)
    assert client._engines["access_log"] is engine          # the same engine is reused
    assert resp.synapse_meta["fast_path"] is True
    assert resp.synapse_meta["tokens_saved"] == 0    # savings come from measured API usage; injected fakes report none, so 0.


# ---------------------------------------------------------------------------
# 2. Multi-schema isolation under one client
# ---------------------------------------------------------------------------

def test_two_schemas_create_isolated_engines(tmp_path):
    raw = _fake_raw_client()
    responses = {AccessLog: ACCESS_CODE, WireTransfer: WIRE_CODE}
    truths = {AccessLog: LOG_TRUTH, WireTransfer: WIRE_TRUTH}
    seen_text = []

    def synth(text, feedback=None):
        seen_text.append(text)
        return WIRE_CODE if "WIRE" in text else ACCESS_CODE

    client = SynapseClient(
        raw, root=str(tmp_path), synthesizer_fn=synth,
        oracle_fn=lambda t: dict(truths[AccessLog] if "GET" in t or "POST" in t else truths[WireTransfer]),
    )

    r1 = client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                       response_format=AccessLog)
    r2 = client.chat.completions.parse(model="m", messages=_messages(WIRE_LINE),
                                       response_format=WireTransfer)

    assert isinstance(r1.choices[0].message.parsed, AccessLog)
    assert isinstance(r2.choices[0].message.parsed, WireTransfer)
    assert set(client._engines) == {"access_log", "wire_transfer"}
    # State namespaces are disjoint under the same root:
    assert (tmp_path / "artifacts" / "access_log" / "pipeline_v1.py").exists()
    assert (tmp_path / "artifacts" / "wire_transfer" / "pipeline_v1.py").exists()
    # Vaults are lazily created per task — paths stay disjoint:
    assert client._engines["access_log"].vault_.path.endswith("vault_access_log.json")
    assert client._engines["wire_transfer"].vault_.path.endswith("vault_wire_transfer.json")


# ---------------------------------------------------------------------------
# 3. Passthrough and create() interception
# ---------------------------------------------------------------------------

def test_create_without_response_format_passes_through(tmp_path):
    raw = _fake_raw_client()
    client = SynapseClient(raw, root=str(tmp_path))
    resp = client.chat.completions.create(model="m", messages=_messages("hello", system=None))

    assert raw.state["raw_calls"] == 1              # the raw client was called
    assert resp.raw is True                          # original response untouched


# create() does not intercept a Pydantic response_format (not a real API
# shape); only parse() is intercepted. See tests/acceptance/test_public_surface.py.


def test_beta_path_official_openai_entrypoint_intercepted(tmp_path):
    client = _client(tmp_path)
    resp = client.beta.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                              response_format=AccessLog)
    assert isinstance(resp.choices[0].message.parsed, AccessLog)
    assert client.state["raw_calls"] == 0


def test_unknown_attributes_forward_to_raw_client(tmp_path):
    raw = _fake_raw_client()
    client = SynapseClient(raw, root=str(tmp_path))
    assert client.embeddings.create(input="x") == "EMBEDDING_OK"


def test_parse_without_schema_passes_through(tmp_path):
    raw = _fake_raw_client()
    client = SynapseClient(raw, root=str(tmp_path))
    resp = client.chat.completions.parse(model="m", messages=_messages("free chat", system=None))
    assert resp.raw_parse is True
    assert raw.state["raw_calls"] == 1


# ---------------------------------------------------------------------------
# 4. Message extraction and task naming
# ---------------------------------------------------------------------------

def test_message_extraction_and_task_naming(tmp_path):
    client = _client(tmp_path)
    client.chat.completions.parse(
        model="m",
        messages=_messages(LOG_LINE, system="Extract the HTTP access log fields strictly."),
        response_format=AccessLog,
    )
    engine = client._engines["access_log"]
    assert engine.task_description == "Extract the HTTP access log fields strictly."
    assert _snake_case("WireTransfer") == "wire_transfer"

    # Explicit task_name override: a new engine with its own func_name.
    custom_code = ACCESS_CODE.replace("def access_log(", "def custom_logs(")
    client2 = SynapseClient(
        _fake_raw_client(), root=str(tmp_path),
        synthesizer_fn=lambda t, f=None: custom_code,
        oracle_fn=lambda t: dict(LOG_TRUTH),
    )
    client2.chat.completions.parse(
        model="m", messages=_messages(LOG_LINE, system=None),
        response_format=AccessLog, synapse_task="custom_logs",
    )
    assert set(client2._engines) == {"custom_logs"}
    assert (tmp_path / "artifacts" / "custom_logs" / "pipeline_v1.py").exists()


def test_multimodal_user_content_supported(tmp_path):
    client = _client(tmp_path)
    resp = client.chat.completions.parse(
        model="m",
        messages=[
            {"role": "user", "content": [
                {"type": "text", "text": LOG_LINE},
            ]},
        ],
        response_format=AccessLog,
    )
    assert isinstance(resp.choices[0].message.parsed, AccessLog)


# ---------------------------------------------------------------------------
# 5. Aggregate telemetry
# ---------------------------------------------------------------------------

def test_client_summary_aggregates_all_engines(tmp_path):
    raw = _fake_raw_client()

    def synth(text, feedback=None):
        return WIRE_CODE if "WIRE" in text else ACCESS_CODE

    client = SynapseClient(
        raw, root=str(tmp_path), synthesizer_fn=synth,
        oracle_fn=lambda t: dict(WIRE_TRUTH if "WIRE" in t else LOG_TRUTH),
    )
    client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                  response_format=AccessLog)
    client.chat.completions.parse(model="m", messages=_messages(WIRE_LINE),
                                  response_format=WireTransfer)
    for eng in client._engines.values():
        eng.sampler_.probability = lambda fp: 0.0
    client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                  response_format=AccessLog)
    client.chat.completions.parse(model="m", messages=_messages(WIRE_LINE),
                                  response_format=WireTransfer)

    summary = client.summary()
    assert summary["total"]["requests"] == 4
    assert summary["total"]["fast"] == 2
    assert summary["total"]["tokens"] == 0  # measured usage only; fakes report none
    assert set(summary["tasks"]) == {"access_log", "wire_transfer"}

    table = client.telemetry_table()
    assert "access_log" in table and "wire_transfer" in table and "TOTAL" in table


def test_sampler_factory_gives_each_engine_its_own_sampler(tmp_path):
    """Per-task isolation: each engine gets a fresh Sampler from the factory,
    never one shared across tasks."""
    from core.sampler import Sampler

    client = SynapseClient(
        _fake_raw_client(), root=str(tmp_path),
        synthesizer_fn=lambda t, f=None: WIRE_CODE if "WIRE" in t else ACCESS_CODE,
        oracle_fn=lambda t: dict(WIRE_TRUTH if "WIRE" in t else LOG_TRUTH),
        sampler_factory=lambda: Sampler(burn_in_n=1, decay=0.25, p_floor=0.02),
    )
    client.chat.completions.parse(model="m", messages=_messages(LOG_LINE),
                                  response_format=AccessLog)
    client.chat.completions.parse(model="m", messages=_messages(WIRE_LINE),
                                  response_format=WireTransfer)
    samplers = {e.sampler_ for e in client._engines.values()}
    assert len(samplers) == 2                       # two distinct instances
    for e in client._engines.values():
        assert e.sampler_.decay == 0.25             # the factory's tuning is applied


def test_shared_sampler_obj_in_engine_kwargs_is_rejected(tmp_path):
    """A shared sampler would contaminate fingerprints and each task's
    sampler_state, so it is rejected."""
    from core.sampler import Sampler

    with pytest.raises(ValueError, match="sampler_factory"):
        SynapseClient(
            _fake_raw_client(), root=str(tmp_path),
            engine_kwargs={"sampler_obj": Sampler()},
        )
