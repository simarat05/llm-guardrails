from typing import Callable

from pydantic import BaseModel

from .llm import generate_with_context
from .pipeline import Pipeline, PipelineResult
from .retriever import Retriever

NOT_FOUND = "I couldn't find anything about that in the documents."


class RagResult(BaseModel):
    allowed: bool
    answer: str | None = None
    blocked_stage: str | None = None  # "input", "output" or "grounding"
    blocked_by: str | None = None
    sources: list[str] = []
    input_check: PipelineResult
    output_check: PipelineResult | None = None
    grounding: dict | None = None


class GuardedRAG:
    def __init__(self, input_pipeline: Pipeline, output_pipeline: Pipeline,
                 retriever: Retriever,
                 generator: Callable[[str, list[str]], str] = generate_with_context,
                 grounder=None):
        self.input_pipeline = input_pipeline
        self.output_pipeline = output_pipeline
        self.retriever = retriever
        self.generator = generator
        self.grounder = grounder  # any object with check_answer(answer, passages)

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

        grounding = None
        if self.grounder is not None:
            grounding = self.grounder.check_answer(out.final_text, passages)
            if not grounding["grounded"]:
                return RagResult(allowed=False, blocked_stage="grounding",
                                 blocked_by="grounding_nli", sources=sources,
                                 input_check=inp, output_check=out, grounding=grounding)

        return RagResult(allowed=True, answer=out.final_text, sources=sources,
                         input_check=inp, output_check=out, grounding=grounding)