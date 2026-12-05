import json
import pytest

from intentra import Intentra
from intentra.core.language import detect_language


def build(**kwargs):
    engine = Intentra(**kwargs)
    engine.register("system.shutdown", ["turn off my computer", "bilgisayarımı kapat"], group="system")
    engine.register("system.lockdown", ["lock my computer"], group="system")
    engine.register("environment.lights_off", ["turn off the lights", "ışıkları kapat"], group="home")
    engine.register("call", ["call {contact}"], group="phone")
    return engine


# ---- language detection ----
def test_detects_english_and_turkish():
    assert detect_language("please turn off my computer")[0] == "en"
    assert detect_language("bilgisayarımı kapat lütfen")[0] == "tr"
    assert detect_language("???")[0] is None


def test_language_in_result_when_enabled():
    result = build(language_detection=True).analyze("ışıkları kapat")
    assert result.language == "tr"
    assert result.to_dict()["language"] == "tr"
    assert "Language: tr" in result.explain()


def test_language_off_by_default():
    assert build().analyze("turn off the lights").language is None


# ---- typo correction ----
def test_typo_correction_fixes_slot_pattern_literal():
    engine = build(typo_correction=True)
    result = engine.analyze("cal Ayşe")
    # 'cal' is too short to be corrected (3 chars): stays unknown
    assert result.status == "unknown"
    result = engine.analyze("calll Ayşe")
    assert result.intent == "call"
    assert result.entities == {"contact": "Ayşe"}
    assert result.corrections[0] == {"from": "calll", "to": "call"}
    assert result.corrected_text == "call Ayşe"
    assert "Typo correction" in result.explain()


def test_typo_correction_keeps_slot_values():
    engine = build(typo_correction=True)
    result = engine.analyze("call Kemal")
    assert result.entities == {"contact": "Kemal"}
    assert result.corrections == ()


def test_typo_correction_off_by_default():
    assert build().analyze("calll Ayşe").status == "unknown"


# ---- groups ----
def test_group_on_result_and_groups_listing():
    engine = build()
    assert engine.groups() == {
        "system": ("system.shutdown", "system.lockdown"),
        "home": ("environment.lights_off",),
        "phone": ("call",),
    }
    assert engine.analyze("lock my computer").group == "system"


def test_analyze_restricted_to_groups():
    engine = build()
    assert engine.analyze("turn off the lights", groups=["system"]).status == "unknown"
    assert engine.analyze("turn off the lights", groups=["home"]).intent == "environment.lights_off"


def test_groups_string_rejected_and_bad_group():
    with pytest.raises(TypeError):
        build().analyze("x", groups="system")
    with pytest.raises(ValueError):
        Intentra().register("a", ["foo bar"], group=" ")


# ---- trainable classifier ----
DATA = {
    "system.shutdown": ["power down the machine", "switch the pc off", "shutdown my pc now", "bilgisayarı söndür"],
    "environment.lights_off": ["darken the room", "kill the lamps", "make it dark in here", "odayı karart"],
    "system.lockdown": ["secure my pc", "put a password screen on", "lock the machine down"],
}


def test_train_and_fallback_classification():
    engine = build()
    stats = engine.train(DATA, epochs=30)
    assert stats["accuracy"] >= 0.9
    result = engine.analyze("switch the pc off please")
    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.candidates[0].match_type == "classifier"
    assert "Classifier" in result.explain()


def test_patterns_win_over_classifier():
    engine = build()
    engine.train(DATA, epochs=30)
    result = engine.analyze("turn off the lights")
    assert result.candidates[0].match_type == "exact"


def test_low_probability_is_unknown():
    engine = build(classifier_threshold=0.99)
    engine.train(DATA, epochs=2)
    assert engine.analyze("what is the weather").status == "unknown"


def test_train_from_json_file_and_save_load(tmp_path):
    engine = build()
    path = tmp_path / "intents.json"
    path.write_text(json.dumps([{"text": t, "intent": i} for i, ts in DATA.items() for t in ts]))
    engine.train(str(path), epochs=30)
    model = tmp_path / "model.json"
    engine.save_model(str(model))

    other = build()
    other.load_model(str(model))
    assert other.analyze("darken the room").intent == "environment.lights_off"


def test_train_validation():
    engine = build()
    with pytest.raises(ValueError):
        engine.train({"nope": ["a b"], "system.shutdown": ["c d"]})
    with pytest.raises(ValueError):
        engine.train({"call": ["x y"]})
    with pytest.raises(ValueError):
        engine.train(DATA, epochs=0)
    with pytest.raises(RuntimeError):
        engine.save_model("x.json")


def test_classifier_respects_negation_and_groups():
    engine = build()
    engine.train(DATA, epochs=30)
    assert engine.analyze("do not switch the pc off").status == "negated"
    assert engine.analyze("switch the pc off", groups=["home"]).intent != "system.shutdown"
