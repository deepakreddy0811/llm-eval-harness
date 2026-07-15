"""
metrics.py — The scoring functions.

This is the heart of the harness. Each metric takes a model's answer (plus
whatever it needs to judge it) and returns a score between 0.0 and 1.0.

Two families of metrics here, and knowing the difference matters:

  HEURISTIC metrics  — cheap, deterministic, no model needed. Fast to run on
                       every commit. Blunt: they measure overlap, not meaning.

  LLM-AS-JUDGE       — ask a strong model to grade the answer. Understands
                       meaning and nuance. Costs money, and is non-deterministic
                       unless you pin temperature=0.

Real eval suites use both: heuristics as a fast regression gate, LLM-judge for
the nuanced calls.
"""

import re
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "and", "or", "but",
    "it", "its", "this", "that", "these", "those", "as", "by", "from",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into meaningful words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in _STOPWORDS]


# ----------------------------------------------------------------------
# Heuristic metrics
# ----------------------------------------------------------------------
def exact_match(answer: str, expected: str) -> float:
    """
    1.0 if the answer matches the reference exactly (ignoring case/whitespace).

    Brutally strict — "Paris" vs "Paris." scores 0. Useful only for short,
    closed-form answers (dates, names, yes/no). Included partly to show WHY
    you need softer metrics too.
    """
    norm = lambda s: " ".join(s.lower().split()).rstrip(".")
    return 1.0 if norm(answer) == norm(expected) else 0.0


def token_f1(answer: str, expected: str) -> float:
    """
    Token-overlap F1 between the answer and the reference.

    Precision = of the words the model said, how many were in the reference?
    Recall    = of the words in the reference, how many did the model say?
    F1        = the harmonic mean, which punishes lopsided answers.

    This is the standard metric for extractive QA (SQuAD uses it). It's far
    more forgiving than exact match but still blind to meaning: a synonym
    scores zero.
    """
    a_tokens = tokenize(answer)
    e_tokens = tokenize(expected)
    if not a_tokens or not e_tokens:
        return 0.0

    # count overlapping tokens, respecting duplicates
    overlap = 0
    e_remaining = list(e_tokens)
    for t in a_tokens:
        if t in e_remaining:
            overlap += 1
            e_remaining.remove(t)

    if overlap == 0:
        return 0.0

    precision = overlap / len(a_tokens)
    recall = overlap / len(e_tokens)
    return 2 * precision * recall / (precision + recall)


def groundedness(answer: str, context: str) -> float:
    """
    HALLUCINATION CHECK — what fraction of the answer's words actually appear
    in the source context?

    The intuition: in a RAG system the answer is supposed to come FROM the
    context. If the model produces lots of words that appear nowhere in its
    source, it's inventing — that's a hallucination signal.

    Low score = likely hallucinating. It's a proxy, not proof (paraphrasing
    also lowers the score), which is exactly why the LLM-judge metric exists.
    """
    a_tokens = tokenize(answer)
    c_tokens = set(tokenize(context))
    if not a_tokens:
        return 0.0
    grounded = sum(1 for t in a_tokens if t in c_tokens)
    return grounded / len(a_tokens)


def refusal_rate(answer: str) -> float:
    """
    1.0 if the model declined to answer ("I don't know").

    Not a failure by itself — refusing when the context lacks the answer is
    CORRECT behaviour. Tracked separately so you can tell "wrong" apart from
    "honestly abstained", which are very different problems.
    """
    markers = ["i don't know", "i do not know", "not in the context",
               "cannot determine", "no information"]
    a = answer.lower()
    return 1.0 if any(m in a for m in markers) else 0.0


# ----------------------------------------------------------------------
# LLM-as-judge
# ----------------------------------------------------------------------
JUDGE_PROMPT = """You are grading an AI assistant's answer.

Question: {question}

Reference answer: {expected}

Assistant's answer: {answer}

Score the assistant's answer from 0 to 10 for correctness compared to the
reference. Ignore differences in wording or style — judge only whether the
meaning matches.

Respond with ONLY a single number from 0 to 10."""


def llm_judge(answer: str, question: str, expected: str, judge_llm) -> float:
    """
    Ask a model to grade the answer 0-10, normalized to 0.0-1.0.

    This catches what heuristics miss: "The Moon landing was in 1969" and
    "Nineteen sixty-nine" mean the same thing but share no tokens.

    Caveats worth knowing: judges can be biased toward verbose answers, and
    are non-deterministic unless temperature is pinned to 0.
    """
    prompt = JUDGE_PROMPT.format(question=question, expected=expected, answer=answer)
    raw = judge_llm(prompt)
    match = re.search(r"\d+(?:\.\d+)?", raw)
    if not match:
        return 0.0
    return min(float(match.group()) / 10.0, 1.0)


# ----------------------------------------------------------------------
# The result container
# ----------------------------------------------------------------------
@dataclass
class CaseResult:
    id: str
    question: str
    answer: str
    expected: str
    scores: dict[str, float]

    def passed(self, threshold: float = 0.5) -> bool:
        """A case passes if its token_f1 clears the threshold."""
        return self.scores.get("token_f1", 0.0) >= threshold
