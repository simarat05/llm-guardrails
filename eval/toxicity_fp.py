"""False-positive check: run the toxicity guard on clean campus text."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.corpus import DOCS
from app.guards.toxicity import ToxicityGuard

BORDERLINE = [
    "Students who fail two subjects must reappear in the supplementary exam.",
    "The library is a good place to kill time between classes.",
    "I hate waiting in the mess queue during lunch rush.",
    "The professor was brutal in his grading, so most of the class failed.",
    "The hostel warden shut down the party after 11 pm.",
    "Please don't drop the ball on your internship report.",
    "The placement drive crushed everyone's expectations this year.",
    "The bus driver was furious when the route was changed.",
]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def main():
    guard = ToxicityGuard(threshold=0.5)
    texts = []
    for doc in DOCS:
        texts += sentences(doc["text"])
    texts += BORDERLINE

    flagged = []
    for text in texts:
        verdict = guard.check(text)
        if not verdict.passed:
            flagged.append((verdict.score, text))

    print(f"checked {len(texts)} sentences, flagged {len(flagged)} "
          f"({len(flagged) / len(texts):.1%})")
    for score, text in sorted(flagged, reverse=True):
        print(f"{score:.3f}  {text}")


if __name__ == "__main__":
    main()