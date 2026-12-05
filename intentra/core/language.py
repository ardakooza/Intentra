"""Lightweight, dependency-free language detection."""

from typing import Dict, FrozenSet, Optional, Tuple

from .normalizer import normalize

# Small stopword profiles. Detection is a heuristic for short chat messages,
# not a general-purpose language identifier.
_STOPWORDS: Dict[str, FrozenSet[str]] = {
    "en": frozenset(
        "the a an is are was to of and in on my me i you it this that for with "
        "please turn off lock call set what want how can do not don t your".split()
    ),
    "tr": frozenset(
        "ve bir bu şu ile için ben beni bana benim sen mi mı mu mü lütfen kapat "
        "aç ara bilgisayarı bilgisayarımı ışıkları değil çok ne nasıl var yok "
        "da de ki gibi daha en".split()
    ),
    "de": frozenset(
        "der die das und ist ein eine ich du nicht mit für bitte schalte mein "
        "meinen computer aus ein".split()
    ),
    "es": frozenset(
        "el la los las y es un una yo tú no con para por favor apaga mi mis "
        "ordenador enciende llama".split()
    ),
    "fr": frozenset(
        "le la les et est un une je tu ne pas avec pour s il vous éteins mon "
        "ma appelle allume".split()
    ),
}

# Characters that are strong evidence for a language.
_SPECIAL_CHARS: Dict[str, str] = {
    "tr": "ışğçöüİ",
    "de": "äöüß",
    "es": "ñ¿¡",
    "fr": "éèêàçœ",
}


def detect_language(text: str) -> Tuple[Optional[str], float]:
    """Guess the language of ``text``.

    Returns ``(code, confidence)``, or ``(None, 0.0)`` when there is no
    evidence. The confidence is the share of the total evidence won by the
    best language (0.0-1.0).
    """
    words = normalize(text).split()
    if not words:
        return None, 0.0

    scores: Dict[str, float] = {}
    for language, stopwords in _STOPWORDS.items():
        scores[language] = float(sum(1 for word in words if word in stopwords))

    lowered = text.casefold()
    for language, chars in _SPECIAL_CHARS.items():
        scores[language] += 1.5 * sum(lowered.count(char.casefold()) for char in chars)

    total = sum(scores.values())
    if total <= 0:
        return None, 0.0

    best = max(scores, key=lambda key: scores[key])
    return best, round(scores[best] / total, 4)
