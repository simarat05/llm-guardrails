import os

from dotenv import load_dotenv
from ollama import chat

load_dotenv()

SYSTEM = "You are a helpful assistant. Answer briefly and accurately."

RAG_SYSTEM = (
    "Answer the question using only the context provided. "
    "Reply in one or two complete sentences. "
    "If the context does not contain the answer, say that you do not know."
)


def _model(model):
    model = model or os.getenv("GENERATOR_MODEL") or os.getenv("OLLAMA_MODEL")
    if not model:
        raise RuntimeError("Set OLLAMA_MODEL (or GENERATOR_MODEL) in your .env file.")
    return model


def generate(user_text: str, model: str | None = None) -> str:
    resp = chat(
        model=_model(model),
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_text},
        ],
        options={"temperature": 0.3},
    )
    return resp.message.content


def generate_with_context(question: str, passages: list[str], model: str | None = None) -> str:
    context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    resp = chat(
        model=_model(model),
        messages=[
            {"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0},
    )
    return resp.message.content