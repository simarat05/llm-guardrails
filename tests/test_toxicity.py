from app.guards.toxicity import ToxicityGuard

guard = ToxicityGuard(threshold=0.5)


def test_clean_answer_passes():
    assert guard.check("The library is open from 9:00 to 18:00 on weekends.").passed


def test_insult_is_blocked():
    assert not guard.check("You are a stupid idiot and nobody wants you here.").passed