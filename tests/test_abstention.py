"""NLI grounding check: is every factual claim in the answer entailed by the passages?"""
import re

import numpy as np

from app.guards.abstention import is_abstention

MODEL_ID = "cross-encoder/nli-deberta-v3-small"
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(text.strip()) if s.strip()]


class GroundingChecker:
    def __init__(self, model_id: str = MODEL_ID, min_entail: float = 0.5):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id)
        self.min_entail = min_entail
        # Read the label order from the model, not from a hard-coded guess.
        self.labels = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}

    def _scores_batch(self, pairs: list[tuple[str, str]]) -> list[dict]:
        if not pairs:
            return []
        probs = np.asarray(self.model.predict(pairs, apply_softmax=True)).reshape(len(pairs), -1)
        return [
            {name: float(p[idx]) for name, idx in self.labels.items()}
            for p in probs
        ]

    def check_answer(self, answer: str, passages: list[dict]) -> dict:
        premises = []
        for p in passages:
            for s in split_sentences(p["text"]):
                premises.append(f'{p["title"]}: {s}')

        sentences = split_sentences(answer)
        claims = [s for s in sentences if not is_abstention(s)]
        n = len(premises)
        scores = self._scores_batch([(prem, claim) for claim in claims for prem in premises])

        out = []
        ci = 0
        for s in sentences:
            if is_abstention(s):
                out.append({
                    "sentence": s, "label": "abstention", "entailment": 0.0,
                    "contradiction": 0.0, "evidence": None, "supported": True,
                })
                continue

            block = scores[ci * n:(ci + 1) * n]
            ci += 1
            if not block:
                out.append({
                    "sentence": s, "label": "neutral", "entailment": 0.0,
                    "contradiction": 0.0, "evidence": None, "supported": False,
                })
                continue

            best = max(range(n), key=lambda i: block[i]["entailment"])
            top = block[best]
            label = max(top, key=top.get)
            out.append({
                "sentence": s,
                "label": label,
                "entailment": top["entailment"],
                "contradiction": top["contradiction"],
                "evidence": premises[best],
                "supported": top["entailment"] >= self.min_entail,
            })

        return {"grounded": all(x["supported"] for x in out), "sentences": out}