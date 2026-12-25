# SYNAPSE-0: compiling repeated LLM extraction into verified parsers

Technical report, v1.0 · December 2026 · Leonardo Medina

Every measured number in this report is tagged with the results file and field it comes from and is
recomputed by `python scripts/check_readme_numbers.py docs/REPORT.md` (also run in CI).

## Abstract

Pipelines that extract structured data with a large language model pay the full price on every
request, even when the request looks exactly like the thousand before it. SYNAPSE-0 replaces that
with a live compile-verify-repair loop: the model writes a small Python parser for each input
layout, the parser is checked against the model's own answers before it serves anything, and
matching requests then run as plain code with zero tokens. On 150 real OpenSSH log lines, with a
small model answering and a stronger model writing the parser, it made 89<!-- = 1 - rs.synapse.llm_calls / rs.baseline.llm_calls ; pct -->% fewer model calls and
used 89<!-- = 1 - (rs.synapse.prompt_tokens + rs.synapse.completion_tokens) / (rs.baseline.prompt_tokens + rs.baseline.completion_tokens) ; pct -->% fewer tokens than calling the model per request, with the same accuracy and 0<!-- = rs.synapse.silent_corruptions ; int --> silently
wrong answers. On 450 synthetic records across two models it cut calls by 63<!-- = 1 - r3.synapse.llm_calls / r3.baseline.llm_calls ; pct -->% and 50<!-- = 1 - nm.synapse.llm_calls / nm.baseline.llm_calls ; pct -->%. The
report also documents where it failed: a small model alone compiled nothing on the real logs, and
on true/false fields a parser can repeat a model's mistake.

## 1. Problem

A structured-extraction call reads a text (a log line, an invoice, a shipping notice) and returns
fields under a schema. In production most inputs follow a few layouts that repeat. Calling a model
on each of them spends tokens and latency on work whose answer could be computed, and every call is
another chance for a confident wrong answer. Writing parsers by hand solves the cost but not the
change: formats drift, and a hand-written parser breaks silently.

The question SYNAPSE-0 asks is whether the model can write and maintain the parsers itself, online,
without ever serving an answer that has not been checked.

## 2. Design

**The loop.** The first request of a task goes to the model (the *oracle*), which answers in JSON
under the schema. The model is then asked to write a parser for that input. A candidate is promoted
only if it passes three gates: G0, it parses as safe Python (restricted AST, `re` and `math` only);
G1, run in a sandboxed worker process, its output validates against the schema, every number and
text value it returns occurs in the input, and it agrees with the oracle; G2, it reproduces every
case in a regression vault of earlier verified inputs. Promoted parsers are immutable and versioned.

**One parser per layout (the portfolio).** Each input is fingerprinted by its structure. A new
layout gets its own parser part; the parts are composed into one artifact and routed by
fingerprint, so a repair adds a part and never rewrites a working one. A layout whose repair fails
twice is given up and served by the model directly.

**Trust after promotion.** Compiled answers are audited on a sample: the oracle answers the same
input and the two are compared. Audit outcomes feed a sequential probability ratio test per parser;
when it declares drift, the layout is quarantined and served by the model until a repair passes the
gates. An audit the model fails to answer is never counted as evidence. When nothing can be trusted,
the request gets the model's answer: the fallback costs a call, never correctness.

**Split models.** A parser is written once and runs many times, so the model that writes it
need not be the one that answers and audits every day. An optional synthesis model handles every
synthesis call; its calls and tokens count in SYNAPSE-0's totals.

## 3. Evaluation

**Corpora.** A synthetic corpus of 450 records in 3 domains (web access logs, payment notices,
shipments), regenerable from a fixed seed, 150 per domain in stream order: 90 training records in
one layout, 30 in a layout that replaces it, and 30 holdout records in layouts that never appeared
before. And one real-world domain, `ssh_auth`: 150 sshd lines from Loghub's OpenSSH sample
(Zhu et al., ISSRE 2023), with day, time, process id, remote IP and a failed-login flag taken from
the dataset's structured CSV and a fixed rule per event template. No model produced any label.

**Models.** Qwen3.8-27B (Groq free tier), Nemotron 3.5 Lightning (NVIDIA free endpoints), with
reasoning turned off. **Baseline:** one call per record with the engine's own oracle prompt, so the
only difference between the two lanes is the SYNAPSE-0 machinery.

**Measurement.** A result counts only if no provider rate limit forced a failure and the run is
complete. Qwen runs include the pause the harness inserts between calls to fit the free tier in
their latency; in later runs that pause is timed separately and excluded.

## 4. Results

### 4.1 Real-world logs

| 150 real OpenSSH lines | Plain LLM (Nemotron) | SYNAPSE-0, Nemotron alone | SYNAPSE-0, Qwen writes the parser |
|---|---|---|---|
| Accuracy | 1.000<!-- = rs.baseline.field_accuracy.all ; f3 --> | 1.000<!-- = rn.synapse.field_accuracy.all ; f3 --> | 1.000<!-- = rs.synapse.field_accuracy.all ; f3 --> |
| Silently wrong answers | 0<!-- = rs.baseline.silent_corruptions ; int --> | 0<!-- = rn.synapse.silent_corruptions ; int --> | 0<!-- = rs.synapse.silent_corruptions ; int --> |
| Model calls | 150<!-- = rs.baseline.llm_calls ; int --> | 170<!-- = rn.synapse.llm_calls ; int --> | 16<!-- = rs.synapse.llm_calls ; int --> |
| Tokens | 39<!-- = rs.baseline.prompt_tokens + rs.baseline.completion_tokens ; k -->K | 59<!-- = rn.synapse.prompt_tokens + rn.synapse.completion_tokens ; k -->K | 4.5<!-- = (rs.synapse.prompt_tokens + rs.synapse.completion_tokens) / 1000 ; f1 -->K |
| Answered with no model call | 0 | 11<!-- = rn.synapse.zero_llm_share ; pct -->% | 90<!-- = rs.synapse.zero_llm_share ; pct -->% |
| Mean latency | 686<!-- = mean_ms(rs, baseline) ; int --> ms | 2,697<!-- = mean_ms(rn, synapse) ; int --> ms | 81<!-- = mean_ms(rs, synapse) ; int --> ms |

With Nemotron alone, SYNAPSE-0 lost on cost: all 36<!-- = rn.runs[0].domains.ssh_auth.telemetry.synthesis_calls ; int --> parsers it wrote failed the gates (each missed
the host name between the time and `sshd[`, so none matched the line it was given), every request
fell back to the model, and the failed repairs added calls. Nothing wrong was served. With Qwen
writing the parser, the first parser covered all 150 lines, including the layouts it had never
seen; the model was called 1<!-- = rs.runs[0].domains.ssh_auth.telemetry.synthesis_calls ; int --> time to write it and 15<!-- = rs.runs[0].domains.ssh_auth.telemetry.oracle_calls ; int --> times to answer and audit, and every audit
agreed. Compiled requests took 1.4<!-- = p50_ms(rs, synapse, fast) ; f1 --> ms median.

### 4.2 Synthetic corpus, two models

| 450 records | Qwen: plain | Qwen: SYNAPSE-0 | Nemotron: plain | Nemotron: SYNAPSE-0 |
|---|---|---|---|---|
| Accuracy (all) | 0.998<!-- = r3.baseline.field_accuracy.all ; f3 --> | 1.000<!-- = r3.synapse.field_accuracy.all ; f3 --> | 0.982<!-- = nm.baseline.field_accuracy.all ; f3 --> | 0.989<!-- = nm.synapse.field_accuracy.all ; f3 --> |
| Silently wrong answers | 1<!-- = r3.baseline.silent_corruptions ; int --> | 0<!-- = r3.synapse.silent_corruptions ; int --> | 8<!-- = nm.baseline.silent_corruptions ; int --> | 5<!-- = nm.synapse.silent_corruptions ; int --> |
| Model calls | 450<!-- = r3.baseline.llm_calls ; int --> | 166<!-- = r3.synapse.llm_calls ; int --> | 450<!-- = nm.baseline.llm_calls ; int --> | 224<!-- = nm.synapse.llm_calls ; int --> |
| Answered with no model call | 0 | 68<!-- = r3.synapse.zero_llm_share ; pct -->% | 0 | 60<!-- = nm.synapse.zero_llm_share ; pct -->% |
| Repairs accepted | — | 10<!-- = r3.synapse.heals_succeeded ; int --> / 12<!-- = r3.synapse.heals_triggered ; int --> | — | 16<!-- = nm.synapse.heals_succeeded ; int --> / 20<!-- = nm.synapse.heals_triggered ; int --> |

Accuracy differences of a few records between lanes are within run-to-run noise; the claim is equal
accuracy at a fraction of the calls. The Qwen figures are run 3 of three clean runs (calls 242<!-- = r1.synapse.llm_calls ; int -->,
226<!-- = r2.synapse.llm_calls ; int --> and 166<!-- = r3.synapse.llm_calls ; int --> as the audit design improved).

![Cumulative model calls per domain over 150 synthetic requests](cost_curve.svg)

The cost curve (Qwen, run 3) shows the mechanism: calls flatten while a layout is learned, rise
when a new layout arrives, and flatten again.

## 5. What failed

1. **The first design lost.** One parser that grew to cover every layout made more calls than the
   plain model on Nemotron (456<!-- = n2.synapse.llm_calls ; int --> against 450<!-- = n2.baseline.llm_calls ; int -->) and accepted 3<!-- = n2.synapse.heals_succeeded ; int --> of 52<!-- = n2.synapse.heals_triggered ; int --> repairs. Recording every
   rejection showed why (the model was asked to rewrite a parser for layouts it was not shown), and
   led to the portfolio.
2. **A small model may not write usable parsers** (section 4.1). The gates turned that into a cost,
   not an error; the split-model design turned it into a saving.
3. **Unverifiable fields propagate errors.** A true/false value cannot be found in the text, so only
   audits can catch a wrong one. On Nemotron, 3<!-- = wrong(nm, synapse, fast) ; int --> compiled answers were wrong on the field
   `express` in one unseen layout; in two of them the model itself gave the same wrong answer, and
   the parser repeated it deterministically.
4. **Format changes can cost more than the plain model.** The payment notices' change took 37<!-- = calls(r3, payment_notice, 90, 120) ; int -->
   calls for 30 requests on Qwen and 38<!-- = calls(nm, payment_notice, 90, 120) ; int --> on Nemotron. On Qwen, 6<!-- = r3.synapse.synthesis_rejections.truncated ; int --> repairs were cut off at a
   900-token budget, since raised to 1,600 and not yet re-measured.
5. **The tail is slower.** Repairs land in the slowest requests: on Nemotron the 95th-percentile
   latency was 1.9<!-- = p95_ms(nm, synapse) ; s1 --> s against 1.3<!-- = p95_ms(nm, baseline) ; s1 --> s for the plain model.

## 6. Related work

Evaporate (Arora et al., VLDB 2023) showed that a model which writes extraction functions from a
sample of a document collection reads far fewer documents (110× fewer across 16 real settings), and
that ensembling candidate functions with weak supervision can beat direct extraction. SYNAPSE-0
targets a different setting: a live stream whose formats change while it runs, one verified parser
per layout, repair of only the layout that changed, statistical audits after promotion, and no
served answer that failed a check. Response caches, including semantic ones, return stored answers
for similar prompts and cannot produce a value they have never seen; a parser can.
LILAC (Jiang et al., FSE 2024) parses logs with an LLM and an adaptive cache of the templates it
produces, cutting LLM queries by orders of magnitude on Loghub, the benchmark family of the real-world
domain here; it extracts log templates, while SYNAPSE-0 extracts typed fields under a schema with
provenance checks and post-promotion audits. FrugalGPT (Chen, Zaharia and Zou, 2023) cascades models
from cheapest to most expensive and reports up to 98% lower cost at the accuracy of the best single
model; SYNAPSE-0's fallback is a two-tier cascade of that kind, with a first tier that calls no model.

## 7. Limits and next steps

One real-world domain, regular enough that one parser covered it; two models; few runs. The next
steps are a rule that keeps a parser from repeating a model's mistake on fields that cannot be
checked against the text, more real datasets with less regular layouts, and more models on both
sides of the split.

## Reproducibility

Code, corpora, results files and this report are in the repository. `python -m pytest -q` runs
offline. `python -m benchmarks.live_eval --dry-run` checks both corpora; `--live` reruns any table
above; `--validate` rejects incomplete or rate-limited runs. Every behavior described here is
pinned by an acceptance test in `tests/acceptance/`, and CI recomputes every number in this report.

<!-- sources: r1=results/groq_qwen_portfolio_run1.json r2=results/groq_qwen_portfolio_run2.json r3=results/groq_qwen_portfolio_run3.json nm=results/nvidia_nemotron_portfolio_run1.json rn=results/nvidia_nemotron_ssh_auth_run1.json rs=results/split_nemotron_qwen_ssh_auth_run1.json n2=results/nvidia_nemotron_rewrite_run2.json -->
