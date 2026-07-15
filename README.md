# LLM Evaluation Harness

A framework for measuring the quality of LLM answers — correctness, hallucination, and abstention — across a fixed test set, with a CI gate that fails the build when quality regresses.

Built with **Python**, no heavy dependencies.

---

## Why

"The new prompt seems better" is not a measurement. Model and prompt changes are invisible without a test set: an edit that fixes one case silently breaks three others, and nobody notices until production. This harness turns answer quality into a number you can track, compare, and gate on.

It also encodes a lesson that's easy to learn the hard way — **no single metric is trustworthy on its own**. A model that refuses every question can outscore a model that hallucinates, on the exact same metric. Multiple metrics, read together, are what make failures legible.

---

## What it measures

| Metric | What it catches | Type |
|---|---|---|
| `exact_match` | Verbatim correctness | Heuristic |
| `token_f1` | Correctness, tolerant of wording | Heuristic |
| `groundedness` | **Hallucination** — words not present in the source | Heuristic |
| `refused` | Honest abstention vs. wrong answers | Heuristic |
| `llm_judge` | Semantic correctness a heuristic can't see | LLM-as-judge |

Heuristics are free, deterministic, and fast enough to run on every commit. The LLM judge understands meaning but costs money and needs `temperature=0` to be reproducible. Production suites use both: heuristics as the fast gate, the judge for nuance.

---

## The demo

Three stub models, each with a distinct failure mode, run against the same test set:

```
metric                    good_model hallucinating_model          lazy_model
----------------------------------------------------------------------------
exact_match                    0.286               0.000               0.286
token_f1                       0.742               0.087               0.286
groundedness                   0.571               0.074               0.000
refused                        0.429               0.000               1.000
llm_judge                      0.743               0.086               0.286
```

Reading it:

- **`hallucinating_model`** produces fluent, confident answers with no basis in the source. Its groundedness collapses to `0.074` — that's the hallucination signal, and it's the failure mode that matters most in production because the output *looks* correct.
- **`lazy_model`** refuses everything. It's useless, yet it beats the hallucinator on `token_f1` and ties `good_model` on `exact_match`. That's the trap: read one metric and you'd ship the wrong model.
- **`good_model`** extracts real answers and correctly abstains when the context doesn't contain one (`refused = 0.429` across a set with two unanswerable cases).

---

## Quickstart

```bash
python demo.py                              # compare all three models
python evaluate.py --model good_model       # evaluate one
python evaluate.py --model good_model --json results.json
```

Runs offline with no API key. To evaluate a real model, install `openai`, set `OPENAI_API_KEY`, and register `openai_model` in `app/models.py`.

---

## CI gate

`evaluate.py` exits `1` when the pass rate drops below a floor, so a regression fails the build:

```bash
python evaluate.py --model good_model --min-pass-rate 0.6
echo $?   # 0 = pass, 1 = quality regression
```

```yaml
# .github/workflows/eval.yml
- name: LLM quality gate
  run: python evaluate.py --model good_model --min-pass-rate 0.6
```

---

## Project structure

```
llm-eval-harness/
├── app/
│   ├── dataset.py      # test-case schema + JSONL loader
│   ├── metrics.py      # the scoring functions
│   ├── runner.py       # runs a model over the set, aggregates, reports
│   └── models.py       # models under test + the judge
├── data/
│   └── eval_set.jsonl  # the test set
├── demo.py             # side-by-side model comparison
├── evaluate.py         # CLI + CI gate
└── requirements.txt
```

---

## The test set

JSONL, one case per line — streams well and appends cleanly:

```json
{"id": "apollo_01",
 "question": "Who was the first person to walk on the Moon?",
 "context": "Apollo 11 was the first mission to land humans on the Moon...",
 "expected": "Neil Armstrong was the first person to walk on the lunar surface."}
```

Two cases are deliberately **unanswerable** — the question has nothing to do with the supplied context. The correct behaviour is to refuse. Without cases like these, a harness rewards confident guessing.

---

## Design decisions

**Groundedness as a hallucination proxy.** In a RAG system the answer is supposed to come *from* the context, so words appearing nowhere in the source are a signal the model is inventing. It's a proxy, not proof — paraphrasing lowers the score too — which is precisely why the LLM judge exists alongside it.

**Refusal tracked, not penalised.** Abstaining when the context lacks the answer is correct. Folding that into a correctness score would conflate "wrong" with "honestly didn't know" — two very different problems with different fixes.

**Metrics decoupled from the runner.** Each metric is a pure function returning `0.0–1.0`. Adding one means writing a function and registering it; the loop, the models, and the report don't change.

**The judge is a parameter, not a dependency.** `run_eval(cases, model, judge_llm=None)` runs heuristics only. Free metrics gate every commit; paid ones run when you ask for them.

**Temperature pinned to 0.** An eval that returns different numbers on identical input isn't a measurement.

---

## Roadmap

- Retrieval metrics (precision@k, recall@k) to evaluate the retriever separately from the generator
- Track results over time to catch slow drift across model versions
- Per-category breakdowns to surface which *kinds* of question fail
- Bootstrap confidence intervals — a 7-case set can't distinguish 0.74 from 0.71
- An adversarial split targeting known failure modes
