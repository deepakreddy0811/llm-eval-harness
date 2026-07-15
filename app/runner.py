"""
runner.py — Runs a model over the dataset and scores every case.

The flow:
    for each test case:
        1. ask the model the question (with its context)
        2. score the answer with every metric
        3. record the result
    then aggregate into a report

Keeping the runner separate from the metrics means you can add a metric
without touching the loop, and swap models without touching either.
"""

from statistics import mean
from typing import Callable

from app.dataset import TestCase
from app.metrics import (
    CaseResult,
    exact_match,
    token_f1,
    groundedness,
    refusal_rate,
    llm_judge,
)

ANSWER_PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context: {context}

Question: {question}

Answer:"""


def run_eval(
    cases: list[TestCase],
    model_llm: Callable[[str], str],
    judge_llm: Callable[[str], str] | None = None,
) -> list[CaseResult]:
    """
    Run `model_llm` over every case and score it.

    `judge_llm` is optional — if omitted, only the heuristic metrics run.
    That's deliberate: heuristics are free and fast, so you can gate every
    commit on them and reserve the paid judge for deeper runs.
    """
    results = []
    for case in cases:
        prompt = ANSWER_PROMPT.format(context=case.context, question=case.question)
        answer = model_llm(prompt)

        scores = {
            "exact_match": exact_match(answer, case.expected),
            "token_f1": token_f1(answer, case.expected),
            "groundedness": groundedness(answer, case.context),
            "refused": refusal_rate(answer),
        }
        if judge_llm is not None:
            scores["llm_judge"] = llm_judge(answer, case.question, case.expected, judge_llm)

        results.append(
            CaseResult(
                id=case.id,
                question=case.question,
                answer=answer,
                expected=case.expected,
                scores=scores,
            )
        )
    return results


def aggregate(results: list[CaseResult]) -> dict[str, float]:
    """Average each metric across all cases."""
    if not results:
        return {}
    keys = results[0].scores.keys()
    return {k: mean(r.scores[k] for r in results) for k in keys}


def report(results: list[CaseResult], threshold: float = 0.5) -> str:
    """Render a readable text report of the run."""
    lines = []
    lines.append("=" * 72)
    lines.append("EVALUATION REPORT")
    lines.append("=" * 72)

    for r in results:
        status = "PASS" if r.passed(threshold) else "FAIL"
        lines.append(f"\n[{status}] {r.id}: {r.question}")
        lines.append(f"  expected: {r.expected}")
        lines.append(f"  got:      {r.answer}")
        score_str = "  ".join(f"{k}={v:.2f}" for k, v in r.scores.items())
        lines.append(f"  scores:   {score_str}")

    agg = aggregate(results)
    passed = sum(1 for r in results if r.passed(threshold))

    lines.append("\n" + "-" * 72)
    lines.append(f"SUMMARY: {passed}/{len(results)} cases passed "
                 f"(token_f1 >= {threshold})")
    for k, v in agg.items():
        lines.append(f"  mean {k:<14} {v:.3f}")
    lines.append("-" * 72)
    return "\n".join(lines)
