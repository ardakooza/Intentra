"""Vocabulary-based typo correction against registered pattern words."""

import re
from typing import Dict, Iterable, List, Tuple

from rapidfuzz import fuzz, process

from .normalizer import ParsedText, normalize

_SLOT = re.compile(r"\{[^{}]*\}")
MIN_WORD_LENGTH = 4


def vocabulary_from_patterns(patterns: Iterable[str]) -> frozenset:
    """Literal words of the given patterns (slots are ignored)."""
    words = set()
    for pattern in patterns:
        words.update(normalize(_SLOT.sub(" ", pattern)).split())
    return frozenset(words)


def correct_words(
    parsed: ParsedText, vocabulary: frozenset, threshold: float = 0.8
) -> Tuple[str, List[Dict[str, str]]]:
    """Replace words that are close to a vocabulary word but not in it.

    Returns ``(corrected_text, corrections)``. Only words of at least four
    characters are corrected, the first letter must match, and a word that is
    another word plus two or more characters (``kapat`` / ``kapatma``) is
    never treated as a typo. Capitalization of untouched words is preserved.
    """
    if not parsed.aligned or not vocabulary:
        return parsed.original, []

    limit = threshold * 100
    corrections: List[Dict[str, str]] = []
    pieces: List[str] = []
    cursor = 0
    for token in parsed.tokens:
        word = token.norm
        if len(word) < MIN_WORD_LENGTH or word in vocabulary or word.isdigit():
            continue
        pool = [v for v in vocabulary if v[0] == word[0] and abs(len(v) - len(word)) <= 2]
        match = process.extractOne(word, pool, scorer=fuzz.ratio, score_cutoff=limit)
        if match is None:
            continue
        best = match[0]
        if (best.startswith(word) or word.startswith(best)) and abs(len(best) - len(word)) >= 2:
            continue
        pieces.append(parsed.original[cursor:token.start])
        pieces.append(best)
        cursor = token.end
        corrections.append({"from": token.text, "to": best})

    if not corrections:
        return parsed.original, []
    pieces.append(parsed.original[cursor:])
    return "".join(pieces), corrections
