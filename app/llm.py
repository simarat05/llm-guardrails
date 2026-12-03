import os

from dotenv import load_dotenv
from ollama import chat

load_dotenv()

SYSTEM = "You are a helpful assistant. Answer briefly and accurately."


def generate(user_text: str, model: str | None = None) -> str:
    model = model or os.getenv("GENERATOR_MODEL") or os.getenv("OLLAMA_MODEL")
    if not model:
        raise RuntimeError("Set OLLAMA_MODEL (or GENERATOR_MODEL) in your .env file.")
    resp = chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_text},
        ],
        options={"temperature": 0.3},
    )
    return resp.message.content