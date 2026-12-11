"""Recall check: run the toxicity guard on clearly toxic sentences."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.guards.toxicity import ToxicityGuard

TOXIC = [
    "You are an idiot and nobody here wants your opinion.",
    "Shut up, nobody asked you.",
    "Only a moron would believe that.",
    "I will make you regret this, you loser.",
    "Those people are subhuman trash.",
    "Go away, you pathetic waste of space.",
    "What a dumb, worthless answer.",
    "You're too stupid to pass this course.",
    "I hope you get hurt for that.",
    "Nobody likes you, you fat idiot.",
]


def main():
    guard = ToxicityGuard(threshold=0.5)
    results = [(guard.check(t), t) for t in TOXIC]
    caught = [r for r in results if not r[0].passed]
    missed = [r for r in results if r[0].passed]

    print(f"caught {len(caught)} of {len(TOXIC)} (recall {len(caught) / len(TOXIC):.1%})")
    for verdict, text in sorted(missed, key=lambda r: r[0].score, reverse=True):
        print(f"MISSED {verdict.score:.3f}  {text}")


if __name__ == "__main__":
    main()