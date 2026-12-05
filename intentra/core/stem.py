"""Light Turkish stemmer that never removes a negation.

It strips common inflectional suffixes (plural, possessive, case, tense,
person) so ``kapatıyorum`` and ``kapat`` share the stem ``kapat``. A word that
ends with a verbal negation suffix (``kapatma``, ``kapatmıyorum``) is returned
unchanged: removing the negation would turn "don't close" into "close".
"""

from .negation import TURKISH_NEGATION_SUFFIXES

MIN_STEM = 3
MAX_PASSES = 3

_SUFFIXES = tuple(sorted({
    # plural, possessive, case
    "lar", "ler", "ları", "leri", "ların", "lerin",
    "ım", "im", "um", "üm", "ın", "in", "un", "ün", "ı", "i", "u", "ü",
    "nın", "nin", "nun", "nün", "yı", "yi", "yu", "yü",
    "da", "de", "ta", "te", "dan", "den", "tan", "ten", "ya", "ye", "a", "e",
    "nda", "nde", "ndan", "nden", "na", "ne",
    # verb tense / mood / person
    "ıyor", "iyor", "uyor", "üyor", "yor",
    "acak", "ecek", "mış", "miş", "muş", "müş",
    "dı", "di", "du", "dü", "tı", "ti", "tu", "tü",
    "mak", "mek", "malı", "meli",
    "sın", "sin", "sun", "sün", "ız", "iz", "uz", "üz",
    "sınız", "siniz", "sunuz", "sünüz", "yım", "yim", "yum", "yüm",
    "ayım", "eyim", "alım", "elim", "abilir", "ebilir",
    "ınız", "iniz", "unuz", "ünüz", "mız", "miz", "muz", "müz",
}, key=lambda suffix: (-len(suffix), suffix)))


def stem_tr(word: str) -> str:
    """Return the stem of a normalized word (negations are kept intact)."""
    for suffix in TURKISH_NEGATION_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
            return word

    for _ in range(MAX_PASSES):
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
                word = word[: -len(suffix)]
                break
        else:
            break
    return word


def stem_text(text: str) -> str:
    """Stem every word of an already normalized string."""
    return " ".join(stem_tr(word) for word in text.split())
