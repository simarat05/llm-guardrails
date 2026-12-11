"""Detect honest abstention sentences such as "I do not know".

These are not factual claims, so the NLI check should not score them.
A sentence containing any digit is never treated as an abstention, so a
number cannot hide inside an "I don't know" phrase.
"""
import re

_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bI (do not|don't|don’t) know\b",
        r"\bI (am|'m|’m) not sure\b",
        r"\bI (could not|couldn't|couldn’t|cannot|can't|can’t) find\b",
        r"\b(context|documents?|passages?|text|information)\b.{0,30}?\b(does|do) not (say|mention|state|specify|provide|contain|include|cover)\b",
        r"\bnot (mentioned|specified|stated|provided|covered) in (the )?(context|documents?|passages?|text)\b",
    ]
]


def is_abstention(sentence: str) -> bool:
    if re.search(r"\d", sentence):
        return False
    return any(p.search(sentence) for p in _PATTERNS)