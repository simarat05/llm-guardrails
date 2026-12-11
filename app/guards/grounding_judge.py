import os

from dotenv import load_dotenv
from ollama import chat
from pydantic import BaseModel

from .grounding import split_sentences

load_dotenv()

RUBRIC = """You check whether a claim is supported by a document.
You will get a DOCUMENT and a CLAIM. Say supported=true only if the document,
read with ordinary reasoning, establishes the claim. Paraphrases count, and simple
comparisons count (for example, 80 percent is at least 75 percent).
Say supported=false if the claim adds facts the document does not state, or contradicts it.
Reply with JSON only: {"supported": bool, "reason": "<one short sentence>"}"""


class JudgeOut(BaseModel):
    supported: bool
    reason: str


class GroundingJudge:
    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL")
        if not self.model:
            raise RuntimeError("Set OLLAMA_MODEL in your .env file.")

    def _ask(self, document: str, claim: str) -> JudgeOut:
        resp = chat(
            model=self.model,
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": f"DOCUMENT:\n{document}\n\nCLAIM:\n{claim}"},
            ],
            format=JudgeOut.model_json_schema(),
            options={"temperature": 0},
        )
        return JudgeOut.model_validate_json(resp.message.content)

    def check_answer(self, answer: str, passages: list[dict]) -> dict:
        document = "\n".join(f"{p['title']}: {p['text']}" for p in passages)
        results = []
        for sentence in split_sentences(answer):
            try:
                out = self._ask(document, sentence)
                ok, reason = out.supported, out.reason
            except Exception as e:
                # An unverified answer is not allowed through, so a judge error fails closed
                ok, reason = False, f"judge_error: {type(e).__name__}"
            results.append({
                "sentence": sentence,
                "label": "entailment" if ok else "not_supported",
                "entailment": 1.0 if ok else 0.0,
                "contradiction": 0.0,
                "evidence": reason,
                "supported": ok,
            })
        return {"grounded": bool(results) and all(r["supported"] for r in results),
                "sentences": results}
    