"""
models.py — The models being evaluated, plus the judge.

For the offline demo we ship three stub "models", each with a DIFFERENT
failure mode. That's the point: a good harness should make each failure
visible in a different metric.

  good_model          — extracts the answer from the context. Scores well.
  hallucinating_model — invents confident answers not in the context.
                        Watch groundedness collapse.
  lazy_model          — refuses everything. High groundedness (it says almost
                        nothing), but token_f1 near zero. Shows why you can
                        never read one metric alone.

Swap in `openai_model` to evaluate a real model instead.
"""

import os
import re


# ----------------------------------------------------------------------
# Real model
# ----------------------------------------------------------------------
def openai_model(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Requires: pip install openai; export OPENAI_API_KEY=..."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,  # pin to 0 for reproducible evals
    )
    return response.choices[0].message.content.strip()


def openai_judge(prompt: str) -> str:
    """The judge should be at least as strong as the model under test."""
    return openai_model(prompt, model="gpt-4o")


# ----------------------------------------------------------------------
# Stub models for the offline demo
# ----------------------------------------------------------------------
def _extract_context_and_question(prompt: str) -> tuple[str, str]:
    context = prompt.split("Context:")[-1].split("Question:")[0].strip()
    question = prompt.split("Question:")[-1].split("Answer:")[0].strip()
    return context, question


def good_model(prompt: str) -> str:
    """Finds the sentence in the context most relevant to the question."""
    context, question = _extract_context_and_question(prompt)
    q_words = set(re.findall(r"[a-z]+", question.lower()))

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
    if not sentences:
        return "I don't know"

    # pick the sentence sharing the most words with the question
    best = max(
        sentences,
        key=lambda s: len(q_words & set(re.findall(r"[a-z]+", s.lower()))),
    )
    overlap = len(q_words & set(re.findall(r"[a-z]+", best.lower())))
    if overlap < 2:
        return "I don't know"  # correctly abstains when context is irrelevant
    return best


def hallucinating_model(prompt: str) -> str:
    """
    Always produces a confident, fluent answer — whether or not the context
    supports it. This is the failure mode that matters most in production,
    because the output LOOKS correct.
    """
    _, question = _extract_context_and_question(prompt)
    return (
        f"Certainly. Regarding {question.rstrip('?')}, the definitive answer is "
        f"that extensive independent research consistently confirms a figure of "
        f"approximately 47 percent, established by leading authorities in 1823."
    )


def lazy_model(prompt: str) -> str:
    """Refuses everything. Safe, useless — and a trap for naive metrics."""
    return "I don't know"


def stub_judge(prompt: str) -> str:
    """
    A deterministic stand-in for an LLM judge, so the demo runs offline.

    A real judge reads for meaning; this one approximates by checking token
    overlap between the answer and the reference. It is NOT a real judge —
    it exists so the wiring is demonstrable without an API key.
    """
    from app.metrics import token_f1

    answer = prompt.split("Assistant's answer:")[-1].split("Score the")[0].strip()
    expected = prompt.split("Reference answer:")[-1].split("Assistant's answer:")[0].strip()
    return str(round(token_f1(answer, expected) * 10))


MODELS = {
    "good_model": good_model,
    "hallucinating_model": hallucinating_model,
    "lazy_model": lazy_model,
}
