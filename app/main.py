from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from .chat import ChatResult, GuardedChat
from .pipeline import PipelineResult
from .policy import load_output_pipeline, load_pipeline

app = FastAPI(title="LLM Guardrails", version="0.2.0")


class CheckRequest(BaseModel):
    text: str


@lru_cache
def get_pipeline():
    # Built once on first use, then reused for every request
    return load_pipeline()


@lru_cache
def get_chat():
    return GuardedChat(get_pipeline(), load_output_pipeline())


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain `def` (not async): guard checks are blocking, so FastAPI runs them in a thread pool
@app.post("/check", response_model=PipelineResult)
def check(req: CheckRequest):
    return get_pipeline().run(req.text)


@app.post("/chat", response_model=ChatResult)
def chat_endpoint(req: CheckRequest):
    return get_chat().ask(req.text)