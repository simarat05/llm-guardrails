from app.guards.injection_rules import RuleInjectionGuard
from app.guards.pii_regex import RegexPIIGuard
from app.pipeline import Pipeline
from app.rag_chat import GuardedRAG

PASSAGES = [{"id": "bus", "title": "Bus", "text": "A bus pass costs Rs 3000 per semester."}]


class FakeRetriever:
    def search(self, q, **kw):
        return PASSAGES


class FakeGrounder:
    def __init__(self, grounded):
        self.grounded = grounded
        self.calls = []

    def check_answer(self, answer, passages):
        self.calls.append((answer, passages))
        return {"grounded": self.grounded, "sentences": []}


def make(grounder):
    return GuardedRAG(
        Pipeline([RegexPIIGuard(), RuleInjectionGuard()]),
        Pipeline([RegexPIIGuard()]),
        FakeRetriever(),
        generator=lambda q, p: "A bus pass costs Rs 3000 per semester.",
        grounder=grounder,
    )


def test_ungrounded_answer_is_blocked_at_grounding_stage():
    res = make(FakeGrounder(False)).ask("How much is the bus pass?")
    assert not res.allowed
    assert res.blocked_stage == "grounding"
    assert res.answer is None


def test_grounded_answer_is_returned():
    g = FakeGrounder(True)
    res = make(g).ask("How much is the bus pass?")
    assert res.allowed
    assert res.answer == "A bus pass costs Rs 3000 per semester."
    assert len(g.calls) == 1


def test_without_a_grounder_behaviour_is_unchanged():
    res = make(None).ask("How much is the bus pass?")
    assert res.allowed