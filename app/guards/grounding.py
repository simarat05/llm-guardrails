import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Natural language inference model: given a premise and a hypothesis, it says
# whether the premise entails, contradicts, or is neutral toward the hypothesis.
MODEL_ID = "cross-encoder/nli-deberta-v3-small"


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


class GroundingChecker:
    def __init__(self, model_id: str = MODEL_ID, min_entail: float = 0.5):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()
        self.id2label = {i: label.lower() for i, label in self.model.config.id2label.items()}
        if not {"entailment", "contradiction"} <= set(self.id2label.values()):
            raise RuntimeError(f"Unexpected NLI labels: {self.id2label}")
        self.min_entail = min_entail

    def _scores(self, premise: str, hypothesis: str) -> dict:
        enc = self.tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0]
        return {self.id2label[i]: float(p) for i, p in enumerate(probs)}

    def check_answer(self, answer: str, passages: list[dict]) -> dict:
        # Each sentence gets its document title, so "On Sundays, dinner..."
        # still carries the subject "Hostel mess".
        premises = [f"{p['title']}: {s}" for p in passages for s in split_sentences(p["text"])]
        results = []
        for sentence in split_sentences(answer):
            best_scores, best_premise = {"entailment": 0.0}, ""
            for premise in premises:
                scores = self._scores(premise, sentence)
                if scores.get("entailment", 0.0) > best_scores.get("entailment", 0.0):
                    best_scores, best_premise = scores, premise
            entail = best_scores.get("entailment", 0.0)
            results.append({
                "sentence": sentence,
                "label": max(best_scores, key=best_scores.get) if best_premise else "neutral",
                "entailment": round(entail, 3),
                "contradiction": round(best_scores.get("contradiction", 0.0), 3),
                "evidence": best_premise,
                "supported": entail >= self.min_entail,
            })
        return {"grounded": bool(results) and all(r["supported"] for r in results),
                "sentences": results}