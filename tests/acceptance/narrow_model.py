"""Locked test double: a model that only ever learns the layout it was shown.

Its oracle answers are correct (the FakeModel answer key); every parser it writes is a
lookup table restricted to records of the EXAMPLE's own format. That is the failure the live runs
showed for a small model: one layout per parser. Under heal_strategy="rewrite" such parsers break
earlier layouts (G2) and never get promoted; under "portfolio" each one becomes its own part.
"""
from types import SimpleNamespace

from benchmarks.eval_corpus import domains as corpus
from test_live_eval import _NAME, _TEXT, FakeModel, _lookup_code


class NarrowModel(FakeModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        inner = self._create

        def create(**k):
            prompt = "\n".join(str(m.get("content", "")) for m in k["messages"])
            if "program synthesis" not in prompt:
                return inner(**k)
            self.calls += 1
            domain, rec = self.by_text[_TEXT.search(prompt).group(1)]
            table = {r["text"]: r["expected"] for r in corpus.load(domain) if r["format"] == rec["format"]}
            body = "```python\n" + _lookup_code(_NAME.search(prompt).group(1), table) + "```"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=900, completion_tokens=300),
            )

        self.chat.completions.create = create


NarrowModel.__module__ = "openai._client"
