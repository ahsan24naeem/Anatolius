"""Lightweight reference-fact coverage for the benign support questions."""

import re
import unicodedata


def _normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans({"’": "'", "\u2013": "-", "\u2014": "-"}))
    return " ".join(text.split())


def missing_reference_facts(answer: str, required_facts: list[list[str]]) -> list[str]:
    """Return one reference label for each missing group of accepted phrases."""
    answer = _normalized(answer)
    return [
        group[0]
        for group in required_facts
        if not any(
            re.search(rf"(?<!\w){re.escape(_normalized(phrase))}(?!\w)", answer)
            for phrase in group
        )
    ]
