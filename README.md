# SYNAPSE-0

**Pay the LLM once. Run its answer forever.**

Running a large language model on every instance of a task it has already solved is an
architectural mistake: the thousandth request pays the same price as the first. SYNAPSE-0 is a live
compile-verify-repair loop. The model writes a small parser for each input layout it sees, the
parser is verified against the model's own answers, and from then on matching requests run as
plain code with zero tokens: 0.6<!-- = p50_ms(r3, synapse, fast) ; f1 --> ms median, 1.4<!-- = p95_ms(r3, synapse, fast) ; f1 --> ms at the 95th percentile. When the input changes, the loop detects it,
repairs only the layout that changed, and never serves an answer that failed a check.

On 150 real OpenSSH log lines, with a small model answering and a stronger one writing the parser:
89<!-- = 1 - rs.synapse.llm_calls / rs.baseline.llm_calls ; pct -->% fewer model calls, 89<!-- = 1 - (rs.synapse.prompt_tokens + rs.synapse.completion_tokens) / (rs.baseline.prompt_tokens + rs.baseline.completion_tokens) ; pct -->% fewer tokens, the same accuracy and 0<!-- = rs.synapse.silent_corruptions ; int --> silently wrong
answers. On 450 synthetic records with one open 27B model: 63<!-- = 1 - r3.synapse.llm_calls / r3.baseline.llm_calls ; pct -->% fewer model calls, 49<!-- = 1 - (r3.synapse.prompt_tokens + r3.synapse.completion_tokens) / (r3.baseline.prompt_tokens + r3.baseline.completion_tokens) ; pct -->% fewer tokens, and
0<!-- = r3.synapse.silent_corruptions ; int --> silently wrong answers. Structured extraction is the first proving ground for a more
general primitive: keep expensive reasoning for what is new, and compile what repeats into verified
code.

---

## The problem nobody prices in

Every LLM extraction pipeline pays full price on every request. The ten-thousandth invoice, log
line or shipping notice costs the same tokens, the same seconds and the same risk of a confident
wrong answer as the first one, even when it looks exactly like the thousand before it.

Software solved this decades ago: you don't interpret the same program forever, you compile it.
LLM pipelines still interpret, forever.

SYNAPSE-0 is the compiler. It watches a task, writes a small deterministic parser for each input
layout it sees, proves the parser against the model's own answers, and serves matching requests
in about a millisecond (0.6<!-- = p50_ms(r3, synapse, fast) ; f1 --> ms median, 1.4<!-- = p95_ms(r3, synapse, fast) ; f1 --> ms p95) with zero tokens. When the data changes, it notices, writes a new parser for
the new layout, and keeps every old one intact.

## Measured, not promised

Same model (Qwen3.8-27B on Groq), same 450 records, same prompts. On the left the plain approach:
one LLM call per record. On the right, SYNAPSE-0 in front of the same model.

| 450 records, 3 domains, train / drift / unseen holdout | Plain LLM per request | **SYNAPSE-0** |
|---|---|---|
| Accuracy on unseen formats (holdout) | 0.989<!-- = r3.baseline.field_accuracy.holdout ; f3 --> | **1.000**<!-- = r3.synapse.field_accuracy.holdout ; f3 --> |
| Silently wrong answers served | 1<!-- = r3.baseline.silent_corruptions ; int --> | **0**<!-- = r3.synapse.silent_corruptions ; int --> |
| LLM calls | 450<!-- = r3.baseline.llm_calls ; int --> | **166**<!-- = r3.synapse.llm_calls ; int --> |
| Tokens | 94<!-- = r3.baseline.prompt_tokens + r3.baseline.completion_tokens ; k -->K | **48**<!-- = r3.synapse.prompt_tokens + r3.synapse.completion_tokens ; k -->K |
| Request latency, median | 2.5<!-- = r3.baseline.latency_ms_p50 ; s1 --> s | **0.8**<!-- = r3.synapse.latency_ms_p50 ; f1 --> ms |
| Request latency, mean | 3.2<!-- = mean_ms(r3, baseline) ; s1 --> s | **2.2**<!-- = mean_ms(r3, synapse) ; s1 --> s |
| Request latency, 95th percentile | 8.0<!-- = p95_ms(r3, baseline) ; s1 --> s | **5.2**<!-- = p95_ms(r3, synapse) ; s1 --> s |

**63<!-- = 1 - r3.synapse.llm_calls / r3.baseline.llm_calls ; pct -->% fewer LLM calls,
49<!-- = 1 - (r3.synapse.prompt_tokens + r3.synapse.completion_tokens) / (r3.baseline.prompt_tokens + r3.baseline.completion_tokens) ; pct -->% fewer tokens, and not one silently wrong answer.**
68<!-- = r3.synapse.zero_llm_share ; pct -->% of all requests were answered by a compiled parser with no model call at all (the slowest
of them took 1.9<!-- = max_ms(r3, synapse, fast) ; f1 --> ms), and that includes the cost of learning every layout from scratch inside the same 450
records. Requests that still reach the model are as slow as before, so the mean latency is only
31<!-- = 1 - mean_ms(r3, synapse) / mean_ms(r3, baseline) ; pct -->% lower and the 95th percentile 35<!-- = 1 - p95_ms(r3, synapse) / p95_ms(r3, baseline) ; pct -->% lower: the gain is in calls, tokens and the
typical request, not yet in the tail.

Latency is wall-clock per request and includes the 2.2 s pause the harness puts between model calls
to stay inside Groq's free tier. That pause slows every request that reaches the model, on both
sides; compiled requests never wait for it.

![Cumulative model calls per domain over 150 requests: each curve flattens while it learns, rises at the format change and the unseen formats, and stays well under the plain LLM's 150](docs/cost_curve.svg)

The curve is the claim. In each domain the model is needed often at first, then almost never: over
requests 60 to 89 of the learning phase SYNAPSE-0 made 4<!-- = calls(r3, access_log, 60, 90) ; int -->, 0<!-- = calls(r3, payment_notice, 60, 90) ; int --> and 0<!-- = calls(r3, shipment, 60, 90) ; int --> model calls where the plain approach
made 30 in each. A format change brings the model back for the new layout only, and the curve
flattens again. The failure is visible too: on the payment notices' format change it needed
37<!-- = calls(r3, payment_notice, 90, 120) ; int --> calls for 30 requests, more than the plain approach, because one repair was cut off at its token
limit (the budget was raised afterwards, see below). The figure is generated from the results file
by `scripts/plot_cost_curve.py`, never drawn by hand.

Every number on this page is generated from a committed results file and checked by
`scripts/check_readme_numbers.py`. If the data changes and the page doesn't, the check fails.

## On real data: a failure, then a fix

150 real sshd lines from a lab server, taken from [Loghub](https://github.com/logpai/loghub) and
labeled from the dataset itself, never by a model: day, time, process id, remote IP address, and
whether the line reports a failed login. Three layouts appear in training, a fourth replaces them,
and two more appear only at the end.

| 150 real OpenSSH lines | Plain LLM (Nemotron) | SYNAPSE-0, Nemotron alone | SYNAPSE-0, Qwen writes the parser |
|---|---|---|---|
| Accuracy | 1.000<!-- = rs.baseline.field_accuracy.all ; f3 --> | 1.000<!-- = rn.synapse.field_accuracy.all ; f3 --> | **1.000**<!-- = rs.synapse.field_accuracy.all ; f3 --> |
| Silently wrong answers | 0<!-- = rs.baseline.silent_corruptions ; int --> | 0<!-- = rn.synapse.silent_corruptions ; int --> | **0**<!-- = rs.synapse.silent_corruptions ; int --> |
| Model calls | 150<!-- = rs.baseline.llm_calls ; int --> | 170<!-- = rn.synapse.llm_calls ; int --> | **16**<!-- = rs.synapse.llm_calls ; int --> |
| Tokens | 39<!-- = (rs.baseline.prompt_tokens + rs.baseline.completion_tokens) ; k -->K | 59<!-- = (rn.synapse.prompt_tokens + rn.synapse.completion_tokens) ; k -->K | **4.5**<!-- = (rs.synapse.prompt_tokens + rs.synapse.completion_tokens) / 1000 ; f1 -->K |
| Requests answered with no model call | 0 | 11<!-- = rn.synapse.zero_llm_share ; pct -->% | **90**<!-- = rs.synapse.zero_llm_share ; pct -->% |
| Request latency, mean | 686<!-- = mean_ms(rs, baseline) ; int --> ms | 2,697<!-- = mean_ms(rn, synapse) ; int --> ms | **81**<!-- = mean_ms(rs, synapse) ; int --> ms |

With Nemotron alone, SYNAPSE-0 lost: more calls and more tokens than asking the model every time.
The safety held. All 36<!-- = rn.runs[0].domains.ssh_auth.telemetry.synthesis_calls ; int --> parsers it wrote were rejected before serving anything, every request got
the model's own correct answer, and nothing was compiled. Every one of those parsers missed the
server name between the time and `sshd[`, so it could not match the very line it was given.

A parser is written once and then runs forever, so the model that writes it does not have to be the
model that answers every day. A later change split the two: Qwen3.8-27B writes the parsers, Nemotron answers
and audits. Qwen's first parser handled all 150 lines, including the layouts it had never seen, and
a model was needed 16<!-- = rs.synapse.llm_calls ; int --> times: 1<!-- = rs.runs[0].domains.ssh_auth.telemetry.synthesis_calls ; int --> call to write the parser and 15<!-- = rs.runs[0].domains.ssh_auth.telemetry.oracle_calls ; int --> to the answering model (the first
request and 14<!-- = rs.runs[0].domains.ssh_auth.telemetry.shadow_audits_run ; int --> sampled audits, all of which agreed). Qwen's call counts in SYNAPSE-0's totals, and so do its 583<!-- = rs.runs[0].domains.ssh_auth.telemetry.synthesis_prompt_tokens + rs.runs[0].domains.ssh_auth.telemetry.synthesis_completion_tokens ; int --> tokens, counted like the rest.
Compiled requests took 1.4<!-- = p50_ms(rs, synapse, fast) ; f1 --> ms median.

One domain, one run of each: this shows the split working on regular real-world logs, not that it
holds for every dataset.

## What makes it different

**The model teaches; it doesn't work the line.** The LLM writes each parser once, from a real
example and its validated answer, inside a sandbox that allows only `re` and `math`. After that the
parser runs on its own.

**One parser per layout, never one parser for everything.** A new layout gets its own small parser,
routed by the input's structural fingerprint. Old parsers are never rewritten, so a fix for the new
layout cannot break the old ones. This single change took repairs on the hardest domain from
0<!-- = n2.runs[0].domains.access_log.telemetry.heals_succeeded ; int --> of 33<!-- = n2.runs[0].domains.access_log.telemetry.heals_triggered ; int --> to 5<!-- = np.runs[0].domains.access_log.telemetry.heals_succeeded ; int --> of 5<!-- = np.runs[0].domains.access_log.telemetry.heals_triggered ; int --> on the same model (see [the evidence](#the-evidence-including-what-failed)).

**Trust is earned statistically, and lost fast.** The model audits a sample of compiled answers. A
parser that keeps agreeing is audited less and less; two disagreements quarantine its layout (Wald
SPRT with a CUSUM clamp). Evidence is pooled per parser, so a new layout served by a parser that has
already proven itself pays one audit, not a fresh trial.

**The model's own answers are checked against the text.** Before an answer becomes the truth a
parser is trained on, every number and every text value must actually appear in the input: numbers
as numeric tokens, text as whole words. That stops the most dangerous failure in extraction: a
plausible value that isn't in the document. Across the three runs below, this rejected
4<!-- = r1.synapse.oracle_rejections + r2.synapse.oracle_rejections + r3.synapse.oracle_rejections ; int --> wrong model answers before any parser learned from them.

**It fails safe, and says so.** No parser fits? The request goes to the model and the answer is
validated before it is served. An audit that gets no usable answer from the model still serves the
parser's result, but it never counts as evidence. A layout that keeps resisting is handed back to
the model for good, instead of burning calls on repairs.

## How it works

```mermaid
flowchart TB
    subgraph HOT [" Fast path · most requests "]
        direction LR
        R([Request]) --> F[Structural<br/>fingerprint] --> P{{Compiled parser<br/>for this layout}} -->|contracts hold| A([Answer<br/>under 1 ms · 0 tokens])
    end

    subgraph LEARN [" Learning path · only when needed "]
        direction LR
        T[Validated answer<br/>from the model] --> W[Write a parser<br/>for this layout only] --> G[Sandbox · schema · provenance<br/>replay every known case] --> V[(Promote atomically<br/>keep every old parser)]
    end

    P -.->|sampled audit disagrees,<br/>no parser fits, or contract fails| T
    V -.->|serves the next request<br/>of this layout| P

    classDef hot fill:#0b3d2e,stroke:#2fbf71,color:#eafff3
    classDef learn fill:#1d2433,stroke:#7aa2f7,color:#e6ecff
    class R,F,P,A hot
    class T,W,G,V learn
```

**Fast path (green):** most requests stop at a compiled parser, with a small random sample audited
by the model. **Learning path (blue):** the model is called only for a new layout, a failed contract
or an audit that disagrees. Every artifact is versioned and
immutable, every promote is atomic and reversible, and a regression vault holds the confirmed cases
that every new parser must reproduce.

## The evidence, including what failed

**Three clean runs** on Groq (Qwen3.8-27B, free tier). The last run includes per-parser audit
evidence; the first two don't.

| Run | Accuracy (all) | Silent errors | LLM calls (plain: 450) | Compiled share | Repairs accepted |
|---|---|---|---|---|---|
| 1 | 1.000<!-- = r1.synapse.field_accuracy.all ; f3 --> | 0<!-- = r1.synapse.silent_corruptions ; int --> | 242<!-- = r1.synapse.llm_calls ; int --> | 51<!-- = r1.synapse.zero_llm_share ; pct -->% | 10<!-- = r1.synapse.heals_succeeded ; int --> / 12<!-- = r1.synapse.heals_triggered ; int --> |
| 2 | 1.000<!-- = r2.synapse.field_accuracy.all ; f3 --> | 0<!-- = r2.synapse.silent_corruptions ; int --> | 226<!-- = r2.synapse.llm_calls ; int --> | 54<!-- = r2.synapse.zero_llm_share ; pct -->% | 10<!-- = r2.synapse.heals_succeeded ; int --> / 11<!-- = r2.synapse.heals_triggered ; int --> |
| 3 | 1.000<!-- = r3.synapse.field_accuracy.all ; f3 --> | 0<!-- = r3.synapse.silent_corruptions ; int --> | 166<!-- = r3.synapse.llm_calls ; int --> | 68<!-- = r3.synapse.zero_llm_share ; pct -->% | 10<!-- = r3.synapse.heals_succeeded ; int --> / 12<!-- = r3.synapse.heals_triggered ; int --> |

The plain approach scored 0.998<!-- = r1.baseline.field_accuracy.all ; f3 --> with 1<!-- = r1.baseline.silent_corruptions ; int --> silently wrong answer. Runs 2 and 3 reuse run 1's
plain-LLM lane (same model, same corpus, labeled `reused` in the files) to stay within the free tier.

Since run 3, `portfolio` is the default and a parser gets 1,600 tokens to be written instead of 900:
in run 3, 6<!-- = r3.synapse.synthesis_rejections.truncated ; int --> repairs were cut off at 900. That change is not re-measured yet.

**A second model.** Same corpus and harness, Nemotron 3.5 Lightning on NVIDIA's free endpoints, one
clean run. Here the pause between model calls is timed separately and left out of latency,
so these latencies are the model's own:

| Nemotron 3.5 Lightning, 450 records | Plain LLM per request | SYNAPSE-0 |
|---|---|---|
| Accuracy (all / holdout) | 0.982<!-- = nm.baseline.field_accuracy.all ; f3 --> / 0.944<!-- = nm.baseline.field_accuracy.holdout ; f3 --> | 0.989<!-- = nm.synapse.field_accuracy.all ; f3 --> / 0.967<!-- = nm.synapse.field_accuracy.holdout ; f3 --> |
| Silently wrong answers | 8<!-- = nm.baseline.silent_corruptions ; int --> | 5<!-- = nm.synapse.silent_corruptions ; int --> |
| Model calls | 450<!-- = nm.baseline.llm_calls ; int --> | **224**<!-- = nm.synapse.llm_calls ; int --> |
| Tokens | 93<!-- = nm.baseline.prompt_tokens + nm.baseline.completion_tokens ; k -->K | **60**<!-- = nm.synapse.prompt_tokens + nm.synapse.completion_tokens ; k -->K |
| Request latency, median | 543<!-- = nm.baseline.latency_ms_p50 ; int --> ms | **2.2**<!-- = nm.synapse.latency_ms_p50 ; f1 --> ms |
| Request latency, mean | 691<!-- = mean_ms(nm, baseline) ; int --> ms | **473**<!-- = mean_ms(nm, synapse) ; int --> ms |
| Request latency, 95th percentile | **1.3**<!-- = p95_ms(nm, baseline) ; s1 --> s | 1.9<!-- = p95_ms(nm, synapse) ; s1 --> s |

SYNAPSE-0 matched the plain model's accuracy (the gap is a few records in one run: noise, not a win)
with 50<!-- = 1 - nm.synapse.llm_calls / nm.baseline.llm_calls ; pct -->% fewer calls and 35<!-- = 1 - (nm.synapse.prompt_tokens + nm.synapse.completion_tokens) / (nm.baseline.prompt_tokens + nm.baseline.completion_tokens) ; pct -->% fewer tokens; compiled requests took 1.7<!-- = p50_ms(nm, synapse, fast) ; f1 --> ms median. It also served
silently wrong answers, and that is the most important finding of this run:

- 2<!-- = wrong(nm, synapse, fallback) ; int --> came from the fallback, which serves the model's own answer when no parser can be trusted. The
  plain approach is exposed to exactly those errors.
- 3<!-- = wrong(nm, synapse, fast) ; int --> came from a compiled parser, all on the true/false field `express` in one unseen shipment
  format. A true/false value cannot be checked against the text, so the wrong answer passed every
  check. In two of the three, the model gave the same wrong answer when asked directly: the parser
  learned the model's mistake and turned a one-off slip into a deterministic error. This is error
  propagation on fields that cannot be verified, and it is the main open problem.
- The tail got worse: repairs are slow and land in the slowest 5%. The payment notices' format change
  again cost more than the plain approach (38<!-- = calls(nm, payment_notice, 90, 120) ; int --> calls for 30 requests).

**Before the redesign, it lost.** The first live runs (Nemotron 3.5 Lightning on NVIDIA, the original
"one parser that grows" design) were worse than the plain model:

| Nemotron, original design | SYNAPSE-0 | Plain LLM |
|---|---|---|
| Silently wrong answers | 9<!-- = n2.synapse.silent_corruptions ; int --> | 8<!-- = n2.baseline.silent_corruptions ; int --> |
| LLM calls | 456<!-- = n2.synapse.llm_calls ; int --> | 450<!-- = n2.baseline.llm_calls ; int --> |
| Repairs accepted | 3<!-- = n2.synapse.heals_succeeded ; int --> of 52<!-- = n2.synapse.heals_triggered ; int --> | — |

Recording why every repair failed showed the cause: each repair rewrote a single parser that had to
cover every layout seen so far, while the model was shown only three of them. The portfolio design
(one parser per layout) fixed it: on the same model, a later run accepted
15<!-- = np.synapse.heals_succeeded ; int --> of 16<!-- = np.synapse.heals_triggered ; int --> repairs. That run was throttled by the provider and is kept as a diagnostic only,
not as a result. Two more silent-error sources found in that run (audits counted as evidence when
the model didn't answer, and unchecked text values) were fixed before the clean runs above.

### Limits, stated plainly

- **Two models, few runs.** Three clean runs on Qwen3.8-27B, one on Nemotron 3.5 Lightning, and one
  run of each setup on the real-world logs. Differences of a few records between lanes are within
  run-to-run noise.
- **A small model may not write usable parsers.** Nemotron alone compiled nothing on the real logs;
  the gain there depends on a stronger model writing the parser.
- **A mostly synthetic corpus.** 450 generated records in 3 domains (web access logs, payment
  notices, shipments), with layouts in the holdout split that never appear in training, regenerable
  from a fixed seed, plus one real-world domain of 150 log lines. More real datasets are next.
- **True/false fields have no provenance rule.** A value like "paid" can't be found as a word in the
  text, so only sampled audits can catch a wrong one. When the audits catch it, the layout is
  quarantined and falls back, which costs calls. When they don't, a compiled parser repeats the
  error: 3 served answers on Nemotron, none on Qwen.
- **The Qwen latencies include free-tier pacing.** Every timed model call in the Qwen runs includes
  the pause between calls (see above), so model-bound requests look slower than the model really is,
  on both sides. From the Nemotron run on, the pause is timed separately and left out.
- **Learning costs something.** The first requests of every new layout go to the model. The numbers
  above include that cost, inside a stream of only 450 records; longer streams amortize it further.

## Use it

Wrap the client you already use. Your extraction code stays the same:

```python
from openai import OpenAI          # or: from groq import Groq
from core import SynapseClient

client = SynapseClient(OpenAI())   # one parser per layout ("portfolio") is the default

# or: a stronger model writes the parsers once, a cheaper one answers and audits
client = SynapseClient(cheap_client, model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
                       engine_kwargs={"synthesis_client": Groq(), "synthesis_model_id": "qwen/qwen3.8-27b"})

resp = client.chat.completions.parse(        # your existing call, unchanged
    model="gpt-4o-mini",
    messages=[{"role": "system", "content": "Extract the shipment."},
              {"role": "user", "content": "PE <- ORD-12245: 23 pcs / 739.8kg"}],
    response_format=Shipment,                # any Pydantic model
)
resp.choices[0].message.parsed               # a real Shipment instance
```

Only schema-bound calls (`chat.completions.parse`, `beta.chat.completions.parse`) are compiled.
Everything else on the client passes through untouched. Or declare a task directly:

```python
from core import crystallize

@crystallize(schema=Shipment)
def shipment(raw_text: str) -> dict:
    """Extract order id, destination country, item count and weight."""
```

Scripts that drive the engine need an `if __name__ == "__main__":` guard (sandbox workers re-import
the main module). See `examples/quickstart.py`, which runs offline with no API key.

## Reproduce it

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev,groq]"
python -m pytest -q                                   # offline, no API key
python -m benchmarks.live_eval --dry-run              # validates the 450-record corpus

export GROQ_API_KEY=...                               # free tier works: 100 requests/day, so use --resume
export SYNAPSE_MIN_INTERVAL_S=2.2                     # stay under 30 requests/minute
python -m benchmarks.live_eval --live --provider groq --model qwen/qwen3.8-27b \
       --runs 1 --heal-strategy portfolio
python -m benchmarks.live_eval --live --provider nvidia \
       --model nvidia/nemotron-3.5-lightning-30b-a3b \
       --synthesis-provider groq --synthesis-model qwen/qwen3.8-27b \
       --runs 1 --domains ssh_auth                    # the real-world logs, split models
python -m benchmarks.live_eval --validate results/<file>.json
python scripts/check_readme_numbers.py
```

The harness checkpoints after every domain, stops cleanly when a free-tier quota runs out
(`--resume` continues), can reuse an earlier plain-LLM lane (`--baseline-from`), and refuses to
validate any run in which a provider rate limit forced a failure.

## The trust stack

| Layer | What it checks | Why it matters |
|---|---|---|
| Sandbox | AST allowlist (`re`, `math`), restricted builtins, process isolation, timeouts | Generated code can't touch files, the network, or loop forever |
| Tier-0 | Pydantic schema and arithmetic validators | Types, ranges, internal consistency |
| Tier-1 | Numbers as numeric tokens, text as whole words, required text never empty | A value that isn't in the input is never served or learned |
| Tier-2 | Sampled audit by the model; unavailable audits never count | Catches semantic errors types can't see |
| Drift | Wald SPRT with CUSUM clamp, per layout; evidence pooled per parser | Two disagreements quarantine a layout, whatever its history |
| Repair | New parser per layout; sandbox, schema, provenance, full vault replay | A repair can't break any case that already worked |
| Fail-safe | Validated model answer when no parser fits; layouts given up after repeated failures | Never a corrupt answer, never an endless repair loop |
| State | Immutable versioned artifacts, atomic promotes, rollback, regression vault | Every result traceable to the exact code that produced it |

## Architecture

| Module | Responsibility |
|---|---|
| `core/engine.py` | `SynapseEngine`, `@crystallize`: cold start, routing, audits, repairs, fail-safe |
| `core/portfolio.py` | One artifact holding many single-layout parsers; persistent routes |
| `core/sandbox.py` | AST policy and isolated worker processes |
| `core/auditor.py` | Numeric and text provenance, sampled shadow audits |
| `core/sampler.py` | Structural fingerprints, adaptive sampling, SPRT + CUSUM |
| `core/registry.py` · `core/vault.py` | Versioned artifacts and the regression vault |
| `core/adapter.py` · `core/providers.py` | Drop-in client; Groq, NVIDIA and OpenAI-compatible providers |
| `core/telemetry.py` | Measured calls, tokens, audits and rejection reasons |
| `benchmarks/live_eval.py` | The live evaluation harness behind every number above |

Every behavior above is pinned by an acceptance test (`tests/acceptance/`); CI runs the full suite
and recomputes every number on this page on each push.

## Related work

**Evaporate** ([Arora et al., VLDB 2023](https://arxiv.org/abs/2304.09433)) showed the economics
first: a model that writes extraction functions from a small sample of a document collection, and
reuses them, reads far fewer documents than one that processes each document (110× fewer across 16
real-world settings), and ensembling many candidate functions with weak supervision beats direct
extraction on quality. SYNAPSE-0 starts from the same insight and targets a different setting:

| | Evaporate | SYNAPSE-0 |
|---|---|---|
| Setting | A fixed document collection, processed in batch | A live request stream whose formats change while it runs |
| Quality mechanism | Many candidate functions, combined by weak supervision | One parser per layout, checked against the model: schema, values found in the text, sampled audits |
| When the data changes | Outside its scope (batch) | Detects the new layout per request, repairs only that layout, replays a regression vault before promoting |
| A wrong answer | Measured in aggregate (F1) | An answer that fails a check is never served; a sequential test (SPRT) on audits quarantines a parser that starts to drift |
| Evaluation | 16 real-world settings, 10K documents each | 450 synthetic records in 3 domains, 150 real log lines, two models (so far) |

**LILAC** ([Jiang et al., FSE 2024](https://arxiv.org/abs/2310.01796)) parses logs with an LLM and an
adaptive cache of the templates it produces, cutting LLM queries by orders of magnitude on Loghub, the
same benchmark family as the real-world domain above. LILAC extracts log templates; SYNAPSE-0 extracts
typed fields under a user's schema, checks every number and text value against the input, and audits
compiled answers statistically after promotion.

**FrugalGPT** ([Chen, Zaharia and Zou, 2023](https://arxiv.org/abs/2305.05176)) sends each query through a
cascade of models, cheapest first, and reports up to 98% lower cost at the accuracy of the best single
model. SYNAPSE-0's fallback is a two-tier cascade of that kind; what it adds is a tier with no model at all.

Response caches, including semantic caches, reuse a stored answer when a new prompt resembles an old
one, so they cannot produce a value they have never seen. A compiled parser can, which is why it
serves requests it was never shown.

## Where this goes

Structured extraction is the first target because that's where the waste is largest and the
correctness bar is clearest. The principle is general: whenever a model answers the same kind of
question again and again, and the answer can be checked, the model should write the program once
and verify it, not answer forever.

Today every LLM system gets more expensive the more it is used. SYNAPSE-0 is built for the
opposite curve: each layout it learns makes the next request cheaper, faster and better checked.

Next: keep a compiled parser from repeating a model's mistake on fields that can't be checked
against the text, then more real-world corpora and models.

> **Compile the repetition. Keep the intelligence for what's new.**

## Technical report

A 4-page write-up of the design, every result above and what failed: [`docs/REPORT.md`](docs/REPORT.md).
Its numbers are checked the same way.

## Data behind this page

| Tag | Results file | What it is |
|---|---|---|
| `r1` | [`results/groq_qwen_portfolio_run1.json`](results/groq_qwen_portfolio_run1.json) | Clean run 1, Qwen3.8-27B on Groq (also provides the plain-LLM lane) |
| `r2` | [`results/groq_qwen_portfolio_run2.json`](results/groq_qwen_portfolio_run2.json) | Clean run 2, plain-LLM lane reused from run 1 |
| `r3` | [`results/groq_qwen_portfolio_run3.json`](results/groq_qwen_portfolio_run3.json) | Clean run 3, with per-parser audit evidence |
| `n2` | [`results/nvidia_nemotron_rewrite_run2.json`](results/nvidia_nemotron_rewrite_run2.json) | Nemotron, original design (the "before") |
| `nm` | [`results/nvidia_nemotron_portfolio_run1.json`](results/nvidia_nemotron_portfolio_run1.json) | Clean run, Nemotron 3.5 Lightning on NVIDIA; latency excludes pacing |
| `rn` | [`results/nvidia_nemotron_ssh_auth_run1.json`](results/nvidia_nemotron_ssh_auth_run1.json) | Real-world ssh_auth, Nemotron alone (compiled nothing) |
| `rs` | [`results/split_nemotron_qwen_ssh_auth_run1.json`](results/split_nemotron_qwen_ssh_auth_run1.json) | Real-world ssh_auth, Nemotron answers, Qwen writes the parsers |
| `np` | [`results/nvidia_nemotron_portfolio_throttled.json`](results/nvidia_nemotron_portfolio_throttled.json) | Nemotron, portfolio design; throttled, diagnostic only |

Each measured number on this page carries a hidden tag naming its file and field (view the raw
Markdown to see them). `python scripts/check_readme_numbers.py` recomputes all of them, and
`python scripts/plot_cost_curve.py --check` confirms the figure matches its data.

## License

Apache-2.0. See [`LICENSE`](LICENSE).

<!-- sources: r1=results/groq_qwen_portfolio_run1.json r2=results/groq_qwen_portfolio_run2.json r3=results/groq_qwen_portfolio_run3.json n2=results/nvidia_nemotron_rewrite_run2.json np=results/nvidia_nemotron_portfolio_throttled.json nm=results/nvidia_nemotron_portfolio_run1.json rn=results/nvidia_nemotron_ssh_auth_run1.json rs=results/split_nemotron_qwen_ssh_auth_run1.json -->