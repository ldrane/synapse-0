"""Every number in README.md that claims a measurement must match its results file.

A measured number is written as  <number><!-- = <expression> ; <format> -->  in the README,
for example  **166**<!-- = r3.synapse.llm_calls ; int -->  or  68<!-- = r3.synapse.zero_llm_share ; pct -->%.
The comment is invisible on GitHub. The separator is `;` because `|` would split a Markdown table cell. Aliases are declared once, in a comment of the form
<!-- sources: r1=results/a.json r2=results/b.json -->.

Expressions: aliases, dotted paths into a results file, numbers, + - * / and parentheses.
`rN.synapse.x` and `rN.baseline.x` are shorthands for `rN.aggregates.synapse.x` / `...baseline.x`;
`rN.meta.x` reads meta; `[i]` indexes a list (`rN.runs[0].domains.x...`). Formats: int, pct (value*100, rounded), f1, f3, k (thousands, rounded),
s1 (milliseconds as seconds, 1 decimal), x (rounded integer, for "N times").
Latency statistics are computed from the per-record rows, so a results file never stores them twice:
`mean_ms(r3, synapse)`, `p50_ms` / `p95_ms(r3, baseline)` (nearest rank), `max_ms(r3, synapse, fast)` (optional lane filter).
`wrong(r3, synapse, fast)` counts rows of a lane with any field wrong (optional lane filter).
`calls(r3, access_log, 60, 90)` sums SYNAPSE-0's model calls over records 60..89 of one domain in run 0.

    python scripts/check_readme_numbers.py            # exit 0 when every tagged number matches
    python scripts/check_readme_numbers.py README.md
"""
import ast
import json
import math
import operator
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)(\*\*)?\s*<!--\s*=\s*(.+?)\s*;\s*(\w+)\s*-->")
SOURCES = re.compile(r"<!--\s*sources:\s*(.+?)\s*-->", re.S)
STATS = ("mean_ms", "p50_ms", "p95_ms", "max_ms")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _resolve(docs: dict, dotted: str):
    alias, _, rest = dotted.partition(".")
    if alias not in docs:
        raise KeyError(f"unknown alias {alias!r}")
    node = docs[alias]
    parts = rest.split(".") if rest else []
    if parts and parts[0] in ("synapse", "baseline"):
        parts = ["aggregates"] + parts
    for part in parts:
        node = node[int(part)] if isinstance(node, list) else node[part]
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        raise TypeError(f"{dotted} is not a number")
    return float(node)


def _latencies(doc: dict, side: str, lane: str | None = None) -> list[float]:
    if side not in ("synapse", "baseline"):
        raise KeyError(f"unknown side {side!r}")
    values = sorted(
        float(rec[side]["latency_ms"])
        for run in doc["runs"]
        for dom in run["domains"].values()
        for rec in dom["records"]
        if lane is None or rec[side].get("lane") == lane
    )
    if not values:
        raise ValueError(f"no {side} records" + (f" in lane {lane!r}" if lane else ""))
    return values


def _wrong(args: list[str], docs: dict) -> float:
    if not 2 <= len(args) <= 3 or args[0] not in docs or args[1] not in ("synapse", "baseline"):
        raise ValueError("wrong takes (alias, side[, lane])")
    lane = args[2] if len(args) == 3 else None
    return float(sum(
        1
        for run in docs[args[0]]["runs"]
        for dom in run["domains"].values()
        for rec in dom["records"]
        if (lane is None or rec[args[1]].get("lane") == lane)
        and not all(rec[args[1]]["field_correct"].values())
    ))


def _stat(name: str, args: list[str], docs: dict) -> float:
    if not 2 <= len(args) <= 3 or args[0] not in docs:
        raise ValueError(f"{name} takes (alias, side[, lane])")
    values = _latencies(docs[args[0]], args[1], args[2] if len(args) == 3 else None)
    if name == "mean_ms":
        return sum(values) / len(values)
    if name == "p50_ms":
        return values[math.ceil(0.50 * len(values)) - 1]
    if name == "p95_ms":
        return values[math.ceil(0.95 * len(values)) - 1]
    return values[-1]


def _calls(args: list, docs: dict) -> float:
    if (len(args) != 4 or args[0] not in docs or not isinstance(args[1], str)
            or not all(isinstance(a, int) for a in args[2:]) or not 0 <= args[2] < args[3]):
        raise ValueError("calls takes (alias, domain, start, stop)")
    records = docs[args[0]]["runs"][0]["domains"][args[1]]["records"]
    if args[3] > len(records):
        raise ValueError(f"{args[1]} has {len(records)} records")
    return float(sum(int(r["synapse"]["llm_calls"]) for r in records[args[2]:args[3]]))


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)):
        return f"{_dotted(node.value)}.{node.slice.value}"
    raise ValueError("unsupported expression")


def evaluate(expr: str, docs: dict) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in STATS
                and not node.keywords and all(isinstance(a, ast.Name) for a in node.args)):
            return _stat(node.func.id, [a.id for a in node.args], docs)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "wrong"
                and not node.keywords and all(isinstance(a, ast.Name) for a in node.args)):
            return _wrong([a.id for a in node.args], docs)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "calls"
                and not node.keywords):
            args = [a.id if isinstance(a, ast.Name) else a.value if isinstance(a, ast.Constant)
                    and type(a.value) is int else None for a in node.args]
            if None in args:
                raise ValueError("calls takes (alias, domain, start, stop)")
            return _calls(args, docs)
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            return _resolve(docs, _dotted(node))
        raise ValueError(f"unsupported expression: {expr!r}")
    return ev(ast.parse(expr, mode="eval"))


def render(value: float, fmt: str) -> str:
    if fmt in ("int", "x"):
        return str(int(round(value)))
    if fmt == "pct":
        return str(int(round(value * 100)))
    if fmt == "f1":
        return f"{value:.1f}"
    if fmt == "f3":
        return f"{value:.3f}"
    if fmt == "k":
        return str(int(round(value / 1000)))
    if fmt == "s1":
        return f"{value / 1000:.1f}"
    raise ValueError(f"unknown format {fmt!r}")


def check(readme: pathlib.Path) -> list[str]:
    text = readme.read_text(encoding="utf-8")
    declared = SOURCES.search(text)
    if not declared:
        return ["no <!-- sources: ... --> declaration"]
    docs = {}
    for pair in declared.group(1).split():
        alias, _, rel = pair.partition("=")
        docs[alias] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    problems = []
    tags = TAG.findall(text)
    if not tags:
        problems.append("no tagged numbers found")
    for shown, _bold, expr, fmt in tags:
        try:
            want = render(evaluate(expr, docs), fmt)
        except Exception as exc:  # report, never crash
            problems.append(f"{expr!r}: {exc}")
            continue
        if shown.replace(",", "") != want:
            problems.append(f"README shows {shown} but {expr} | {fmt} = {want}")
    return problems


def main(argv: list[str]) -> int:
    readme = pathlib.Path(argv[1]) if len(argv) > 1 else ROOT / "README.md"
    problems = check(readme)
    for p in problems:
        print(p)
    count = len(TAG.findall(readme.read_text(encoding="utf-8")))
    print(f"{readme.name}: {count} tagged numbers, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
