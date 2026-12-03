from typing import Callable

from pydantic import BaseModel

from .llm import generate
from .pipeline import Pipeline, PipelineResult


class ChatResult(BaseModel):
    allowed: bool
    answer: str | None = None
    blocked_stage: str | None = None  # "input" or "output"
    blocked_by: str | None = None
    input_check: PipelineResult
    output_check: PipelineResult | None = None


class GuardedChat:
    def __init__(self, input_pipeline: Pipeline, output_pipeline: Pipeline,
                 generator: Callable[[str], str] = generate):
        self.input_pipeline = input_pipeline
        self.output_pipeline = output_pipeline
        self.generator = generator

    def ask(self, text: str) -> ChatResult:
        inp = self.input_pipeline.run(text)
        if not inp.allowed:
            return ChatResult(allowed=False, blocked_stage="input",
                              blocked_by=inp.blocked_by, input_check=inp)

        raw = self.generator(inp.final_text)  # the model sees masked text only
        out = self.output_pipeline.run(raw)
        if not out.allowed:
            return ChatResult(allowed=False, blocked_stage="output",
                              blocked_by=out.blocked_by,
                              input_check=inp, output_check=out)

        return ChatResult(allowed=True, answer=out.final_text,
                          input_check=inp, output_check=out)