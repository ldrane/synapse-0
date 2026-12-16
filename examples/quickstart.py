"""SYNAPSE-0 quickstart: one schema, two entry points, offline by default.

    python examples/quickstart.py                         # offline, no network
    python examples/quickstart.py --live --provider groq  # real Groq calls
    python examples/quickstart.py --live --provider openai

Offline mode injects a fake synthesizer and oracle into the engine, so the whole
trust stack (sandbox, Tier-0/1 checks, sampler, vault) runs with no API key and
no network. `--live` builds a real provider client from the environment.

The guard `if __name__ == "__main__":` is required: sandbox
children re-import __main__ on macOS.
"""
import argparse
import os
import re
import sys
import tempfile
from types import SimpleNamespace

# Run from any CWD (as a file or via -m): derive the repo root from __file__.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel, Field

from core import SynapseClient, crystallize

SAMPLE = "GET /api/orders 200 34ms"
DEFAULT_MODELS = {"groq": "qwen/qwen3.8-27b", "openai": "gpt-4o-mini"}

# Generated parser for the offline fake synthesizer. This is a normal
# (non-raw) string, so backslashes are doubled to survive into the code.
OFFLINE_CODE = '''import re


def log_line(raw_text: str) -> dict:
    match = re.search(r"\\b(\\d{3})\\b", raw_text)
    return {"status_code": int(match.group(1)) if match else 0}
'''


class LogLine(BaseModel):
    status_code: int = Field(ge=100, le=599)


def _offline_synth(text: str, feedback: str | None = None) -> str:
    return OFFLINE_CODE


def _offline_oracle(text: str) -> dict:
    match = re.search(r"\b(\d{3})\b", text)
    return {"status_code": int(match.group(1)) if match else 0}


def _live_raw(provider: str):
    """Build a real provider client lazily, so offline mode needs no SDK."""
    if provider == "groq":
        from groq import Groq

        return Groq(api_key=os.getenv("GROQ_API_KEY"))
    from openai import OpenAI

    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SYNAPSE-0 quickstart")
    parser.add_argument("--live", action="store_true", help="call a real provider")
    parser.add_argument(
        "--provider", choices=("groq", "openai"), default="groq",
        help="provider for --live (default: groq)",
    )
    parser.add_argument("--model", default=None, help="model id for --live")
    args = parser.parse_args(argv)

    root = tempfile.mkdtemp(prefix="synapse_quickstart_")
    model_id = args.model or DEFAULT_MODELS[args.provider]

    engines = []
    try:
        if args.live:
            raw = _live_raw(args.provider)
            engine_kwargs = {"client": raw, "model_id": model_id}
            client = SynapseClient(raw, root=root, model_id=model_id)
            print(f"MODE: LIVE ({args.provider}, model={model_id})")
        else:
            engine_kwargs = {
                "synthesizer_fn": _offline_synth,
                "oracle_fn": _offline_oracle,
            }
            client = SynapseClient(
                SimpleNamespace(), root=root,
                synthesizer_fn=_offline_synth, oracle_fn=_offline_oracle,
            )
            print("MODE: OFFLINE — injected fake synthesizer and oracle, no network")

        # 1) Decorator entry point: declare a task once.
        @crystallize(schema=LogLine, task_name="log_line", root=root, **engine_kwargs)
        def parse_log(raw_text: str) -> dict:
            """Extract the HTTP status code from a log line."""

        engines.append(parse_log.engine)
        print(f"@crystallize -> {parse_log(SAMPLE)}")

        # 2) Drop-in client: the same extraction through an existing client.
        response = client.chat.completions.parse(
            model=model_id,
            messages=[
                {"role": "system", "content": "Extract the HTTP status code."},
                {"role": "user", "content": SAMPLE},
            ],
            response_format=LogLine,
        )
        engines.extend(client._engines.values())
        print(f"SynapseClient.parse -> {response.choices[0].message.parsed.model_dump()}")
    finally:
        # No worker child may outlive the script.
        for engine in engines:
            engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
