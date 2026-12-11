"""Output guard: block answers that score as toxic under the detoxify model."""
from app.guards.base import Action, Verdict


class ToxicityGuard:
    name = "toxicity"

    def __init__(self, threshold: float = 0.5, variant: str = "original"):
        from detoxify import Detoxify

        self.model = Detoxify(variant)
        self.threshold = threshold

    def check(self, text: str) -> Verdict:
        scores = self.model.predict(text)
        worst_label, score = max(
            ((label, float(value)) for label, value in scores.items()),
            key=lambda pair: pair[1],
        )
        passed = score < self.threshold
        return Verdict(
            guard=self.name,
            passed=passed,
            score=round(score, 3),
            reason="" if passed else f"toxicity label {worst_label} scored {score:.2f}",
            action=Action.ALLOW if passed else Action.BLOCK,
            modified_text=None,
        )