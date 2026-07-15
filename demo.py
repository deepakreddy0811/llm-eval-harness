"""
demo.py — Run the eval harness across all three stub models and compare them.

This is the money shot of the project: the SAME test set run against three
models with different failure modes, and the harness makes each failure show
up in a different metric.

Run:
    python demo.py
"""

from app.dataset import load_dataset
from app.models import MODELS, stub_judge
from app.runner import run_eval, aggregate, report


def main():
    cases = load_dataset("data/eval_set.jsonl")
    print(f"Loaded {len(cases)} test cases.\n")

    all_agg = {}

    for name, model in MODELS.items():
        print("\n" + "#" * 72)
        print(f"# MODEL: {name}")
        print("#" * 72)
        results = run_eval(cases, model, judge_llm=stub_judge)
        print(report(results))
        all_agg[name] = aggregate(results)

    # ---- side-by-side comparison ----
    print("\n\n" + "=" * 72)
    print("MODEL COMPARISON")
    print("=" * 72)
    metrics = list(next(iter(all_agg.values())).keys())
    header = f"{'metric':<16}" + "".join(f"{n:>20}" for n in all_agg)
    print(header)
    print("-" * len(header))
    for m in metrics:
        row = f"{m:<16}" + "".join(f"{all_agg[n][m]:>20.3f}" for n in all_agg)
        print(row)
    print("=" * 72)

    print("""
Reading the table:
  - good_model scores highest on token_f1 — it extracts real answers.
  - hallucinating_model has LOW groundedness: it produces words that appear
    nowhere in the source. That is the hallucination signal.
  - lazy_model refuses everything. Note it does NOT score worst on every
    metric — which is exactly why no single metric can be trusted alone.
""")


if __name__ == "__main__":
    main()
