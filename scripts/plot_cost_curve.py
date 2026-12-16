"""Draw the README's cost curve from a committed results file (no plotting library needed).

For each domain, the figure shows the cumulative number of model calls SYNAPSE-0 made over the
150-request stream (90 training, 30 drift, 30 holdout), next to the plain approach's one call per
request. The SVG is generated, never edited: a test regenerates it and compares.

    python scripts/plot_cost_curve.py            # writes docs/cost_curve.svg from run 3
    python scripts/plot_cost_curve.py --check    # exit 1 if the committed SVG is stale
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "groq_qwen_portfolio_run3.json"
OUT = ROOT / "docs" / "cost_curve.svg"

DOMAINS = (("access_log", "Web access logs", "#0072B2"),
           ("payment_notice", "Payment notices", "#D55E00"),
           ("shipment", "Shipments", "#009E73"))
W, H = 760, 400
LEFT, RIGHT, TOP, BOTTOM = 64, 170, 46, 58
PW, PH = W - LEFT - RIGHT, H - TOP - BOTTOM
N = 150
YMAX = 150


def _x(i: float) -> float:
    return round(LEFT + PW * i / N, 1)


def _y(v: float) -> float:
    return round(TOP + PH * (1 - v / YMAX), 1)


def cumulative_calls(doc: dict, domain: str) -> list[int]:
    total, out = 0, [0]
    for rec in doc["runs"][0]["domains"][domain]["records"]:
        total += int(rec["synapse"]["llm_calls"])
        out.append(total)
    return out


def regime_spans(doc: dict, domain: str) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for i, rec in enumerate(doc["runs"][0]["domains"][domain]["records"]):
        if spans and spans[-1][0] == rec["regime"]:
            spans[-1] = (spans[-1][0], spans[-1][1], i + 1)
        else:
            spans.append((rec["regime"], i, i + 1))
    return spans


def render(doc: dict) -> str:
    font = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}' {font}>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>",
         f"<text x='{LEFT}' y='22' font-size='15' font-weight='600' fill='#1a1a1a'>"
         "Model calls over a stream of 150 requests (run 3, Qwen3.8-27B)</text>"]
    shade = {"drift": ("#f3f0e8", "format change"), "holdout": ("#ebeef4", "unseen formats")}
    for regime, a, b in regime_spans(doc, DOMAINS[0][0]):
        if regime in shade:
            fill, label = shade[regime]
            s.append(f"<rect x='{_x(a)}' y='{TOP}' width='{round(_x(b) - _x(a), 1)}' height='{PH}' fill='{fill}'/>")
            s.append(f"<text x='{round((_x(a) + _x(b)) / 2, 1)}' y='{TOP + 14}' font-size='11' fill='#555' "
                     f"text-anchor='middle'>{label}</text>")
        else:
            s.append(f"<text x='{round((_x(a) + _x(b)) / 2, 1)}' y='{TOP + 14}' font-size='11' fill='#555' "
                     f"text-anchor='middle'>learning ({regime})</text>")
    for v in range(0, YMAX + 1, 30):
        s.append(f"<line x1='{LEFT}' y1='{_y(v)}' x2='{LEFT + PW}' y2='{_y(v)}' stroke='#e2e2e2'/>")
        s.append(f"<text x='{LEFT - 8}' y='{round(_y(v) + 4, 1)}' font-size='11' fill='#555' "
                 f"text-anchor='end'>{v}</text>")
    for i in range(0, N + 1, 30):
        s.append(f"<text x='{_x(i)}' y='{TOP + PH + 18}' font-size='11' fill='#555' text-anchor='middle'>{i}</text>")
    s.append(f"<text x='{LEFT + PW / 2}' y='{H - 16}' font-size='12' fill='#333' text-anchor='middle'>"
             "requests served</text>")
    s.append(f"<text transform='translate(18 {TOP + PH / 2}) rotate(-90)' font-size='12' fill='#333' "
             "text-anchor='middle'>cumulative model calls</text>")
    s.append(f"<line x1='{_x(0)}' y1='{_y(0)}' x2='{_x(N)}' y2='{_y(N)}' stroke='#7a7a7a' "
             "stroke-width='2' stroke-dasharray='6 5'/>")
    s.append(f"<text x='{_x(N) + 8}' y='{round(_y(N) + 4, 1)}' font-size='12' fill='#555'>Plain LLM: {N}</text>")
    ends = []
    for key, label, color in DOMAINS:
        pts = cumulative_calls(doc, key)
        path = " ".join(f"{_x(i)},{_y(v)}" for i, v in enumerate(pts))
        s.append(f"<polyline points='{path}' fill='none' stroke='{color}' stroke-width='2.5' "
                 "stroke-linejoin='round'/>")
        ends.append((pts[-1], label, color))
    last_y = None
    for total, label, color in sorted(ends, reverse=True):
        y = _y(total) + 4
        if last_y is not None and y - last_y < 16:
            y = last_y + 16
        last_y = y
        s.append(f"<text x='{_x(N) + 8}' y='{round(y, 1)}' font-size='12' fill='{color}' "
                 f"font-weight='600'>{label}: {total}</text>")
    s.append(f"<line x1='{LEFT}' y1='{TOP + PH}' x2='{LEFT + PW}' y2='{TOP + PH}' stroke='#999'/>")
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main(argv: list[str]) -> int:
    svg = render(json.loads(SOURCE.read_text(encoding="utf-8")))
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != svg:
            print(f"{OUT.relative_to(ROOT)} is stale: run python scripts/plot_cost_curve.py")
            return 1
        print(f"{OUT.relative_to(ROOT)} matches {SOURCE.relative_to(ROOT)}")
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
