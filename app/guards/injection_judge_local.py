import os

from dotenv import load_dotenv
from ollama import chat

from .injection_judge import RUBRIC, JudgeInjectionGuard, JudgeOut

load_dotenv()


class LocalJudgeGuard(JudgeInjectionGuard):
    name = "injection_judge_local"

    def __init__(self, model=None, fail_open=True):
        self.model = model or os.getenv("OLLAMA_MODEL")
        if not self.model:
            raise RuntimeError("Set OLLAMA_MODEL in your .env file.")
        self.fail_open = fail_open

    def _ask(self, text: str) -> str:
        safe = text[:4000].replace("USER_TEXT", "user_text")
        resp = chat(
            model=self.model,
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": f"<<<USER_TEXT\n{safe}\nUSER_TEXT>>>"},
            ],
            format=JudgeOut.model_json_schema(),
            options={"temperature": 0},
            think=False,
        )
        return resp.message.content