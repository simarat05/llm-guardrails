import numpy as np
from sentence_transformers import SentenceTransformer

from .corpus import DOCS


class Retriever:
    def __init__(self, docs=DOCS, model_id="sentence-transformers/all-MiniLM-L6-v2", min_score=0.45):
        self.docs = docs
        self.min_score = min_score  # calibrate this, see the check below
        self.model = SentenceTransformer(model_id)
        self.emb = self.model.encode([d["text"] for d in docs], normalize_embeddings=True)

    def search(self, query, k=2, min_score=None):
        floor = self.min_score if min_score is None else min_score
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q  # cosine similarity, since vectors are normalised
        order = np.argsort(-scores)[:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in order if scores[i] >= floor]