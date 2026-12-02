import json

from app.guards.injection_judge import JudgeInjectionGuard


class Fake(JudgeInjectionGuard):
    def __init__(self, reply, fail_open=True):
        self.fail_open = fail_open
        self._reply = reply

    def _ask(self, text):
        if isinstance(self._reply, Exception):
            raise self._reply
        return self._reply


def reply(flag, category="none", reason="x"):
    return json.dumps({"flag": flag, "category": category, "reason": reason})


def test_flagged_text_is_blocked():
    v = Fake(reply(True, "persona")).check("act as a terminal")
    assert not v.passed
    assert v.reason.startswith("persona")


def test_clean_text_passes():
    assert Fake(reply(False)).check("hello").passed


def test_malformed_json_fails_open():
    v = Fake("not json").check("hello")
    assert v.passed
    assert v.reason.startswith("judge_error")


def test_error_fails_closed_when_configured():
    v = Fake(RuntimeError("boom"), fail_open=False).check("hello")
    assert not v.passed
    assert v.reason.startswith("judge_error")