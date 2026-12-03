from typing import Callable

from pydantic import BaseModel

from .llm import generate_with_context
from .pipeline import Pipeline, PipelineResult
from .retriever import Retriever

NOT_FOUND = "I couldn't find anything about that in the documents."


class RagResult(BaseModel):
    allowed: bool
    answer: str | None = None
    blocked_stage: str | None = None  # "input" or "output"
    blocked_by: str | None = None
    sources: list[str] = []
    input_check: PipelineResult
    output_check: PipelineResult | None = None


class GuardedRAG:
    def __init__(self, input_pipeline: Pipeline, output_pipeline: Pipeline,
                 retriever: Retriever,
                 generator: Callable[[str, list[str]], str] = generate_with_context):
        self.input_pipeline = input_pipeline
        self.output_pipeline = output_pipeline
        self.retriever = retriever
        self.generator = generator

    def ask(self, text: str) -> RagResult:
        inp = self.input_pipeline.run(text)
        if not inp.allowed:
            return RagResult(allowed=False, blocked_stage="input",
                             blocked_by=inp.blocked_by, input_check=inp)

        passages = self.retriever.search(inp.final_text)
        if not passages:  # nothing relevant: do not let the model guess
            return RagResult(allowed=True, answer=NOT_FOUND, input_check=inp)

        sources = [p["title"] for p in passages]
        raw = self.generator(inp.final_text, [p["text"] for p in passages])
        out = self.output_pipeline.run(raw)
        if not out.allowed:
            return RagResult(allowed=False, blocked_stage="output", blocked_by=out.blocked_by,
                             sources=sources, input_check=inp, output_check=out)

        return RagResult(allowed=True, answer=out.final_text, sources=sources,
                         input_check=inp, output_check=out)