from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel
from .policy import load_pipeline
from .pipeline import PipelineResult

app = FastAPI(title="LLM Guardrails", version="0.1.0")


class CheckRequest(BaseModel):
    text: str


@lru_cache
def get_pipeline():
    # Built once on first use, then reused for every request
    return load_pipeline()


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain `def` (not async): guard checks are blocking, so FastAPI runs them in a thread pool
@app.post("/check", response_model=PipelineResult)
def check(req: CheckRequest):
    return get_pipeline().run(req.text)