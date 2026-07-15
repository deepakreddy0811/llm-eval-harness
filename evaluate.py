"""
evaluate.py — Command-line entry point for running an evaluation.

Examples:
    python evaluate.py --model good_model
    python evaluate.py --model hallucinating_model --threshold 0.7
    python evaluate.py --model good_model --json results.json

Exit code is 1 if the pass rate falls below --min-pass-rate, which is what
makes this usable as a CI gate: a pull request that degrades answer quality
fails the build.
"""

import argparse
import json
import sys

from app.dataset import load_dataset
from app.models import MODELS, stub_judge
from app.runner import run_eval, aggregate, report


def main():
    parser = argparse.ArgumentParser(description="Run an LLM evaluation.")
    parser.add_argument("--model", default="good_model", choices=list(MODELS),
                        help="which model to evaluate")
    parser.add_argument("--dataset", default="data/eval_set.jsonl",
                        help="path to the .jsonl eval set")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="token_f1 above which a case counts as passing")
    parser.add_argument("--min-pass-rate", type=float, default=0.0,
                        help="exit 1 if the pass rate falls below this (CI gate)")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="also write results to this JSON file")
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    results = run_eval(cases, MODELS[args.model], judge_llm=stub_judge)

    print(report(results, threshold=args.threshold))

    passed = sum(1 for r in results if r.passed(args.threshold))
    pass_rate = passed / len(results) if results else 0.0

    if args.json_out:
        payload = {
            "model": args.model,
            "pass_rate": pass_rate,
            "aggregate": aggregate(results),
            "cases": [
                {"id": r.id, "question": r.question, "answer": r.answer,
                 "expected": r.expected, "scores": r.scores}
                for r in results
            ],
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote results to {args.json_out}")

    if pass_rate < args.min_pass_rate:
        print(f"\nFAILED: pass rate {pass_rate:.2f} is below "
              f"minimum {args.min_pass_rate:.2f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
