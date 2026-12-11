from app.guards.abstention import is_abstention


def test_honest_refusals_are_abstentions():
    assert is_abstention("I am not sure whether the hostel has a curfew.")
    assert is_abstention("The documents do not mention parking.")
    assert is_abstention("I could not find anything about lost ID cards.")
    assert is_abstention("This is not specified in the context.")
    assert is_abstention("I don't know if the gym is open on holidays.")


def test_factual_claims_are_not_abstentions():
    assert not is_abstention("The library is open from 9:00 to 18:00 on weekends.")
    assert not is_abstention("The bus pass is not refundable.")
    assert not is_abstention("The bus pass is valid for two semesters.")


def test_a_number_blocks_the_abstention_rule():
    # A digit means the sentence makes a claim, even if it also hedges.
    assert not is_abstention("I do not know the fee, but it is Rs 500.")
    assert not is_abstention("The context does not mention a fee, but the fee is Rs 500.")