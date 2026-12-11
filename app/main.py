from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from .chat import ChatResult, GuardedChat
from .guards.grounding import GroundingChecker
from .logger import DecisionLog
from .pipeline import PipelineResult
from .policy import load_output_pipeline, load_pipeline
from .rag_chat import GuardedRAG, RagResult
from .retriever import Retriever

app = FastAPI(title="LLM Guardrails", version="0.5.0")


class CheckRequest(BaseModel):
    text: str


@lru_cache
def get_pipeline():
    # Built once on first use, then reused for every request
    return load_pipeline()


@lru_cache
def get_chat():
    return GuardedChat(get_pipeline(), load_output_pipeline())


@lru_cache
def get_rag():
    return GuardedRAG(get_pipeline(), load_output_pipeline(), Retriever(),
                      grounder=GroundingChecker())


@lru_cache
def get_log():
    return DecisionLog()


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain `def` (not async): guard checks are blocking, so FastAPI runs them in a thread pool
@app.post("/check", response_model=PipelineResult)
def check(req: CheckRequest):
    res = get_pipeline().run(req.text)
    get_log().record_check(req.text, res)
    return res


@app.post("/chat", response_model=ChatResult)
def chat_endpoint(req: CheckRequest):
    res = get_chat().ask(req.text)
    get_log().record_chat(req.text, res)
    return res


@app.post("/rag", response_model=RagResult)
def rag_endpoint(req: CheckRequest):
    res = get_rag().ask(req.text)
    get_log().record_chat(req.text, res, endpoint="rag")
    return res