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

    def check_answer(self, answer: str, passages: list[str]) -> dict:
        premise = " ".join(passages)  # all retrieved text is the evidence
        results = []
        for sentence in split_sentences(answer):
            enc = self.tok(premise, sentence, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                probs = self.model(**enc).logits.softmax(-1)[0]
            scores = {self.id2label[i]: float(p) for i, p in enumerate(probs)}
            label = max(scores, key=scores.get)
            entail = scores.get("entailment", 0.0)
            results.append({
                "sentence": sentence,
                "label": label,
                "entailment": round(entail, 3),
                "contradiction": round(scores.get("contradiction", 0.0), 3),
                "supported": entail >= self.min_entail,
            })
        return {"grounded": all(r["supported"] for r in results), "sentences": results}