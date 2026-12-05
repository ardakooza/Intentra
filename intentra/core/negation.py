"""Negation detection for matched phrases.

A match is *negated* when a negation cue appears shortly before it in the same
clause (``don't turn off my computer``) or, for Turkish-style suffix negation,
when the last word of the pattern carries a negative suffix
(``bilgisayarı kapatma``).
"""

from typing import FrozenSet, Iterable, Optional, Sequence, Tuple

from .normalizer import BOUNDARY_WORDS, normalize

# How many words before a match are searched for a negation cue.
LOOKBACK_WORDS = 4

CUES_BY_LANGUAGE = {
    "en": (
        "not", "never", "no need", "cannot", "can not",
        "don't", "dont", "do not", "doesn't", "doesnt", "does not",
        "didn't", "didnt", "did not", "won't", "wont", "will not",
        "can't", "cant", "shouldn't", "shouldnt", "should not",
        "wouldn't", "wouldnt", "would not", "couldn't", "couldnt", "could not",
    ),
    "tr": ("asla", "sakın", "hiçbir zaman"),
    "de": ("nicht", "nie", "niemals", "kein", "keine", "bloß nicht"),
    "es": ("no", "nunca", "jamás", "jamas", "no quiero", "no hace falta"),
    "fr": ("ne pas", "jamais", "surtout pas", "pas"),
}

_DEFAULT_CUES = tuple(cue for cues in CUES_BY_LANGUAGE.values() for cue in cues)

# Languages that use verb-suffix negation (see TURKISH_NEGATION_SUFFIXES).
SUFFIX_NEGATION_LANGUAGES = frozenset({"tr"})

# Turkish verbal negation suffixes that attach to the verb stem.
TURKISH_NEGATION_SUFFIXES = frozenset({
    "ma", "me", "mayın", "meyin", "mayınız", "meyiniz", "masın", "mesin",
    "mam", "mem", "mamalı", "memeli", "mamalısın", "memelisin",
    "mıyorum", "miyorum", "muyorum", "müyorum",
    "mıyor", "miyor", "muyor", "müyor",
    "mıyoruz", "miyoruz", "muyoruz", "müyoruz",
    "mayacağım", "meyeceğim", "mayacak", "meyecek",
})


def build_cues(
    extra: Optional[Iterable[str]] = None,
    language: Optional[str] = None,
) -> Tuple[Tuple[str, ...], ...]:
    """Return negation cues as word tuples, longest first.

    With ``language`` only that language's built-in cues are used (unknown
    codes fall back to every language); ``extra`` cues always apply.
    """
    base = CUES_BY_LANGUAGE.get(language) if language else None
    if base is None:
        base = _DEFAULT_CUES
    cues = set()
    for cue in tuple(base) + tuple(extra or ()):
        words = tuple(normalize(cue).split())
        if words:
            cues.add(words)
    return tuple(sorted(cues, key=lambda cue: (-len(cue), cue)))


def _region_before(
    words: Sequence[str],
    boundaries: FrozenSet[int],
    start: int,
) -> Tuple[str, ...]:
    """Words before ``start`` that belong to the same clause, nearest last."""
    lower = max(0, start - LOOKBACK_WORDS)
    for boundary in boundaries:
        if lower < boundary <= start:
            lower = boundary
    region = list(words[lower:start])
    for index in range(len(region) - 1, -1, -1):
        if region[index] in BOUNDARY_WORDS:
            region = region[index + 1:]
            break
    return tuple(region)


def _find_in(region: Sequence[str], cues) -> Optional[str]:
    """Return the longest cue in ``region`` (the nearest one on a tie)."""
    best = None
    for index in range(len(region)):
        for cue in cues:
            if tuple(region[index:index + len(cue)]) == cue:
                key = (len(cue), index)
                if best is None or key > best[0]:
                    best = (key, " ".join(cue))
    return best[1] if best else None


def find_cue_before(
    words: Sequence[str],
    boundaries: FrozenSet[int],
    start: int,
    cues,
) -> Optional[str]:
    """Return the negation cue that scopes over a match starting at ``start``."""
    return _find_in(_region_before(words, boundaries, start), cues)


def find_sentence_cue(
    words: Sequence[str],
    boundaries: FrozenSet[int],
    cues,
) -> Optional[str]:
    """Cue for matches without a known position (semantic matches).

    Only single-clause input is considered, because the position of the
    matched meaning is unknown in a multi-clause sentence.
    """
    if boundaries or any(word in BOUNDARY_WORDS for word in words):
        return None
    return _find_in(tuple(words), cues)


def find_suffix_negation(
    pattern_words: Sequence[str],
    words: Sequence[str],
) -> Optional[Tuple[int, str]]:
    """Find the pattern with a negative suffix on its last word.

    Returns ``(start_index, negated_word)``. Only patterns of two or more words
    are considered, so a single-word command is not confused with an
    unrelated word that merely starts the same way.
    """
    if len(pattern_words) < 2:
        return None

    head = tuple(pattern_words[:-1])
    last = pattern_words[-1]
    count = len(pattern_words)

    for start in range(len(words) - count + 1):
        if tuple(words[start:start + count - 1]) != head:
            continue
        word = words[start + count - 1]
        if word.startswith(last) and word[len(last):] in TURKISH_NEGATION_SUFFIXES:
            return start, word
    return None
