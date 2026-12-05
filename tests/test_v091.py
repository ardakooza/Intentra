import pytest

from intentra import Intentra
from intentra.core.stem import stem_tr
from intentra.core.negation import build_cues


def tr_engine(**kw):
    e = Intentra(**kw)
    e.register("system.shutdown", ["bilgisayarı kapat"], group="system")
    e.register("environment.lights_off", ["ışıkları kapat"], group="home")
    return e


def test_stemmer_strips_inflection():
    assert stem_tr("kapatıyorum") == "kapat"
    assert stem_tr("ışıkları") == "ışık"
    assert stem_tr("bilgisayarımı") == "bilgisayar"
    assert stem_tr("kapat") == "kapat"


def test_stemmer_keeps_negation():
    for word in ("kapatma", "kapatmıyorum", "kapatmayın"):
        assert stem_tr(word) == word


def test_stemming_matches_inflected_forms():
    assert tr_engine().analyze("bilgisayarımı kapatıyorum").status == "unknown"
    result = tr_engine(stemming=True).analyze("bilgisayarımı kapatıyorum")
    assert result.intent == "system.shutdown"
    assert result.candidates[0].match_type == "stem"
    assert result.confidence <= 0.95


def test_exact_still_beats_stem():
    result = tr_engine(stemming=True).analyze("bilgisayarı kapat")
    assert result.candidates[0].match_type == "exact"


def test_stemming_does_not_remove_negation():
    engine = tr_engine(stemming=True)
    assert engine.analyze("bilgisayarı kapatma").status == "negated"
    assert engine.analyze("bilgisayarımı kapatmıyorum").status in ("negated", "unknown")
    assert engine.analyze("bilgisayarımı kapatmıyorum").intent is None


def test_language_aware_turkish_auto():
    engine = tr_engine(language_aware=True)
    assert engine.analyze("lütfen bilgisayarımı kapatıyorum").intent == "system.shutdown"
    assert engine.analyze("asla bilgisayarı kapat").status == "negated"


def test_language_aware_english_no_stemming_or_suffix_negation():
    engine = Intentra(language_aware=True)
    engine.register("a", ["turn off my computer"])
    # English text: Turkish suffix negation must not trigger on 'kapatma'-like forms
    assert engine.analyze("please turn off my computer").intent == "a"
    assert engine.analyze("do not turn off my computer").status == "negated"


def test_language_specific_cues():
    assert ("asla",) in build_cues(language="tr")
    assert ("not",) not in build_cues(language="tr")
    assert ("not",) in build_cues(language="en")
    assert ("asla",) in build_cues()  # no language: everything (legacy)
    assert ("my", "cue") in build_cues(["my cue"], language="tr")


def test_turkish_cue_ignored_in_english_text():
    engine = Intentra(language_aware=True)
    engine.register("a", ["turn off my computer"])
    result = engine.analyze("please turn off my computer asla")
    assert result.intent == "a"


def test_language_aware_off_by_default_keeps_legacy():
    engine = Intentra()
    engine.register("a", ["turn off my computer"])
    assert engine.analyze("asla turn off my computer").status == "negated"


def test_classifier_uses_stem_features():
    engine = tr_engine()
    engine.train({
        "system.shutdown": ["bilgisayarı söndür", "makineyi kapatıyorum", "pc'yi kapat"],
        "environment.lights_off": ["lambaları söndür", "odayı karartıyorum", "ışığı kapat"],
    }, epochs=40)
    assert engine.analyze("makineyi kapatıyoruz").intent == "system.shutdown"
