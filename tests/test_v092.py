import json
import warnings

import pytest

from intentra import EvaluationReport, Intentra

DATA = {
    "system.shutdown": [
        "power down the machine", "switch the pc off", "shutdown my pc now",
        "turn the computer off please", "kill the machine power", "power off the pc",
    ],
    "environment.lights_off": [
        "darken the room", "kill the lamps", "make it dark in here",
        "lights out please", "switch the lamps off", "dim everything to dark",
    ],
}


def build():
    e = Intentra()
    e.register("system.shutdown", ["turn off my computer"])
    e.register("environment.lights_off", ["turn off the lights"])
    return e


def test_warns_for_intents_with_few_examples():
    data = {"system.shutdown": ["power down", "switch pc off"], **{"environment.lights_off": DATA["environment.lights_off"]}}
    with pytest.warns(UserWarning, match="system.shutdown"):
        build().train(data, epochs=5)


def test_no_warning_with_enough_examples_or_disabled():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build().train(DATA, epochs=5)
        build().train({"system.shutdown": ["a b"], "environment.lights_off": ["c d"]}, min_examples=0, epochs=2)


def test_stats_list_examples_per_intent():
    stats = build().train(DATA, epochs=5)
    assert stats["examples_per_intent"] == {k: 6 for k in DATA}


def test_validation_split_holds_out_and_reports():
    stats = build().train(DATA, epochs=40, validation_split=0.34)
    report = stats["validation"]
    assert isinstance(report, EvaluationReport)
    assert report.total == 4  # round(6 * 0.34) = 2 per intent
    assert stats["examples"] == 8
    assert 0.0 <= report.accuracy <= 1.0


def test_validation_split_keeps_one_training_example():
    engine = build()
    stats = engine.train(
        {"system.shutdown": ["power down", "switch pc off"], "environment.lights_off": ["darken room", "lamps off"]},
        min_examples=0, validation_split=0.9, epochs=3,
    )
    assert stats["examples"] == 2


def test_evaluate_full_engine_and_report_shape():
    engine = build()
    engine.train(DATA, epochs=40)
    report = engine.evaluate(
        [{"text": "turn off my computer", "intent": "system.shutdown"},
         {"text": "turn off the lights", "intent": "environment.lights_off"},
         {"text": "what is the weather", "intent": "system.shutdown"}]
    )
    assert report.total == 3 and report.correct == 2
    assert report.unknown == 1
    assert report.per_intent["system.shutdown"]["recall"] == 0.5
    assert report.confusion["system.shutdown"]["unknown"] == 1
    assert report.top_confusions[0] == ("system.shutdown", "unknown", 1)
    assert report.errors[0]["text"] == "what is the weather"
    assert "Accuracy" in str(report)
    json.dumps(report.to_dict())


def test_evaluate_classifier_only_and_requires_training():
    engine = build()
    with pytest.raises(RuntimeError):
        engine.evaluate(DATA, classifier_only=True)
    engine.train(DATA, epochs=40)
    report = engine.evaluate(DATA, classifier_only=True)
    assert report.accuracy >= 0.9
    assert report.total == 12


def test_evaluate_accepts_json_path_and_single_intent(tmp_path):
    engine = build()
    path = tmp_path / "val.json"
    path.write_text(json.dumps({"system.shutdown": ["turn off my computer"]}))
    assert engine.evaluate(str(path)).accuracy == 1.0


def test_train_new_argument_validation():
    engine = build()
    with pytest.raises(ValueError):
        engine.train(DATA, validation_split=1.0)
    with pytest.raises(ValueError):
        engine.train(DATA, min_examples=-1)


def test_confusion_table_text():
    engine = build()
    report = engine.evaluate(
        [{"text": "turn off my computer", "intent": "system.shutdown"},
         {"text": "what is the weather", "intent": "system.shutdown"}]
    )
    table = report.confusion_table()
    assert "0: system.shutdown" in table and "1: unknown" in table
    lines = table.splitlines()
    assert lines[1].split()[-2:] == ["1", "1"]


def entity_engine(**kw):
    e = Intentra(typo_correction=True, **kw)
    e.register_entity("room", {"living_room": ["living room", "salon"], "kitchen": ["kitchen"]})
    e.register("light.off", ["turn off the {room:room} lights"])
    e.register("call", ["call {contact}"])
    return e


def test_typo_correction_fixes_entity_values():
    result = entity_engine().analyze("turn off the kithcen lights")
    assert result.intent == "light.off"
    assert result.entities == {"room": "kitchen"}
    assert result.corrections[0] == {"from": "kithcen", "to": "kitchen"}


def test_typo_correction_fixes_entity_synonym():
    assert entity_engine().analyze("turn off the saloon lights").entities == {"room": "living_room"}


def test_entity_typo_correction_can_be_disabled():
    result = entity_engine(typo_entities=False).analyze("turn off the kithcen lights")
    assert result.status == "unknown"


def test_unused_entities_are_not_in_vocabulary():
    e = Intentra(typo_correction=True)
    e.register_entity("color", ["purple"])
    e.register("call", ["call {contact}"])
    assert e.analyze("call purpel").entities == {"contact": "purpel"}
