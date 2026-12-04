import json
import pytest

from intentra import Intentra


def make_engine(**kwargs):
    engine = Intentra(**kwargs)
    engine.register(
        name="system.shutdown",
        patterns=["turn off my computer", "shut down the computer"],
    )
    return engine


def test_phrase_inside_sentence_is_resolved():
    result = make_engine().analyze("I want to turn off my computer")
    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.confidence == 1.0


def test_case_and_punctuation_are_ignored():
    result = make_engine().analyze("PLEASE, TURN OFF MY COMPUTER!")
    assert result.intent == "system.shutdown"
    assert result.candidates[0].match_type == "exact"


def test_unknown_input():
    result = make_engine().analyze("What is the weather today?")
    assert result.status == "unknown"
    assert result.intent is None


def test_equal_score_and_priority_are_ambiguous():
    engine = make_engine()
    engine.register("system.restart", ["turn off my computer"])
    result = engine.analyze("turn off my computer")
    assert result.status == "ambiguous"
    assert result.intent is None
    assert [item.intent for item in result.candidates] == [
        "system.shutdown", "system.restart"
    ]


def test_result_is_json_compatible():
    result = make_engine().analyze("turn off my computer")
    payload = json.loads(result.to_json())
    assert payload["intent"] == "system.shutdown"
    assert payload["candidates"][0]["intent"] == "system.shutdown"


def test_invalid_pattern_type():
    engine = Intentra()
    with pytest.raises(TypeError):
        engine.register("system.shutdown", "turn off my computer")


def test_higher_pattern_weight_wins_candidate_ranking():
    engine = Intentra()
    engine.register("system.sleep", [
        {"value": "turn off my computer", "weight": 0.6}
    ])
    engine.register("system.shutdown", [
        {"value": "turn off my computer", "weight": 0.95}
    ])
    result = engine.analyze("turn off my computer")
    assert result.intent == "system.shutdown"
    assert result.candidates[0].intent == "system.shutdown"
    assert result.candidates[1].intent == "system.sleep"


def test_best_weighted_pattern_is_used_per_intent():
    engine = Intentra()
    engine.register("system.shutdown", [
        {"value": "turn it off", "weight": 0.5},
        {"value": "turn off my computer", "weight": 0.9},
    ])
    result = engine.analyze("please turn off my computer")
    assert result.matched_pattern == "turn off my computer"
    assert result.confidence == 0.9


def test_pattern_weight_must_be_between_zero_and_one():
    engine = Intentra()
    with pytest.raises(ValueError):
        engine.register("system.shutdown", [
            {"value": "turn off", "weight": 1.5}
        ])


def test_string_patterns_keep_default_weight():
    result = make_engine().analyze("turn off my computer")
    assert result.candidates[0].confidence == 1.0


def test_fuzzy_matching_finds_small_typo():
    engine = Intentra(fuzzy_threshold=0.85)
    engine.register("system.shutdown", ["turn off my computer"])
    result = engine.analyze("I want to turn of my computer")
    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.candidates[0].match_type == "fuzzy"
    assert result.confidence >= 0.85


def test_fuzzy_matching_can_be_tightened():
    engine = Intentra(fuzzy_threshold=0.99)
    engine.register("system.shutdown", ["turn off my computer"])
    result = engine.analyze("turn of my computer")
    assert result.status == "unknown"


def test_intent_priority_breaks_equal_score_tie():
    engine = Intentra()
    engine.register("system.sleep", ["turn off my computer"], priority=1)
    engine.register("system.shutdown", ["turn off my computer"], priority=10)
    result = engine.analyze("turn off my computer")
    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.candidates[0].priority == 10


def test_priority_does_not_override_higher_confidence():
    engine = Intentra()
    engine.register("system.sleep", [
        {"value": "turn off my computer", "weight": 0.7}
    ], priority=100)
    engine.register("system.shutdown", [
        {"value": "turn off my computer", "weight": 0.9}
    ], priority=0)
    result = engine.analyze("turn off my computer")
    assert result.intent == "system.shutdown"


def test_same_priority_and_score_remains_ambiguous():
    engine = Intentra()
    engine.register("system.sleep", ["turn off my computer"], priority=5)
    engine.register("system.shutdown", ["turn off my computer"], priority=5)
    result = engine.analyze("turn off my computer")
    assert result.status == "ambiguous"


def test_invalid_priority():
    engine = Intentra()
    with pytest.raises(TypeError):
        engine.register("system.shutdown", ["turn off"], priority=1.5)


def test_invalid_fuzzy_threshold():
    with pytest.raises(ValueError):
        Intentra(fuzzy_threshold=1.5)



def test_decision_trace_records_normalization_and_resolution():
    result = make_engine().analyze("PLEASE, TURN OFF MY COMPUTER!")
    actions = [(step.stage, step.action) for step in result.trace]
    assert ("preprocessing", "normalized") in actions
    assert ("pattern", "matched") in actions
    assert ("ranking", "candidates_ranked") in actions
    assert ("decision", "resolved") in actions


def test_decision_trace_records_rejected_pattern_and_threshold():
    engine = Intentra(fuzzy_threshold=0.99)
    engine.register("system.shutdown", ["turn off my computer"])
    result = engine.analyze("turn of my computer")
    rejected = [
        step for step in result.trace
        if step.stage == "pattern" and step.action == "rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0].details["threshold"] == 0.99
    assert result.status == "unknown"


def test_decision_trace_explains_priority_tiebreak():
    engine = Intentra()
    engine.register("system.sleep", ["turn off my computer"], priority=1)
    engine.register("system.shutdown", ["turn off my computer"], priority=10)
    result = engine.analyze("turn off my computer")
    ranking = next(
        step for step in result.trace
        if step.stage == "ranking" and step.action == "candidates_ranked"
    )
    assert ranking.details["candidates"][0]["intent"] == "system.shutdown"
    assert "Candidate ranking" in result.explain()


def test_unknown_result_contains_reason_in_trace():
    result = make_engine().analyze("weather forecast")
    final_step = result.trace[-1]
    assert final_step.stage == "decision"
    assert final_step.action == "unknown"
    assert "No registered pattern" in final_step.details["reason"]


def test_trace_is_included_in_json_output():
    result = make_engine().analyze("turn off my computer")
    payload = json.loads(result.to_json())
    assert "trace" in payload
    assert payload["trace"][-1]["action"] == "resolved"



def test_trace_explicitly_records_priority_tiebreak():
    engine = Intentra()
    engine.register("system.sleep", ["turn off my computer"], priority=1)
    engine.register("system.shutdown", ["turn off my computer"], priority=10)
    result = engine.analyze("turn off my computer")
    tie_break = [
        step for step in result.trace
        if step.stage == "priority" and step.action == "tie_break_applied"
    ]
    assert len(tie_break) == 1
    assert tie_break[0].details["selected_intent"] == "system.shutdown"
    assert "Priority tie-break" in result.explain()



def test_equal_priority_does_not_claim_priority_tiebreak():
    engine = Intentra()
    engine.register("system.sleep", ["turn off my computer"], priority=5)
    engine.register("system.shutdown", ["turn off my computer"], priority=5)
    result = engine.analyze("turn off my computer")
    assert result.status == "ambiguous"
    assert not any(step.stage == "priority" for step in result.trace)



class FakeSemanticEngine:
    model_name = "fake-multilingual-model"

    def __init__(self, scores):
        self.scores = scores
        self.query_encoded = False

    def encode_query(self, text):
        self.query_encoded = True
        return [0.1, 0.2]

    def similarity(self, query_vector, pattern):
        return self.scores.get(pattern, 0.0)


def test_semantic_engine_resolves_paraphrase(monkeypatch):
    engine = Intentra(semantic=True, semantic_threshold=0.65)
    engine.register(
        "environment.increase_temperature",
        ["increase the room temperature"],
    )
    fake = FakeSemanticEngine({"increase the room temperature": 0.82})
    engine._decision_engine.semantic_engine = fake

    result = engine.analyze("I am freezing in here")

    assert result.status == "resolved"
    assert result.intent == "environment.increase_temperature"
    assert result.candidates[0].match_type == "semantic"
    assert result.confidence == 0.82
    assert fake.query_encoded is True
    assert any(
        step.stage == "semantic" and step.action == "matched"
        for step in result.trace
    )


def test_semantic_similarity_below_threshold_is_rejected():
    engine = Intentra(semantic=True, semantic_threshold=0.75)
    engine.register("environment.increase_temperature", ["increase the room temperature"])
    fake = FakeSemanticEngine({"increase the room temperature": 0.61})
    engine._decision_engine.semantic_engine = fake

    result = engine.analyze("I am freezing in here")

    assert result.status == "unknown"
    assert any(
        step.stage == "semantic" and step.action == "rejected"
        for step in result.trace
    )


def test_exact_match_does_not_need_semantic_fallback():
    engine = Intentra(semantic=True)
    engine.register("system.shutdown", ["turn off my computer"])
    fake = FakeSemanticEngine({})
    engine._decision_engine.semantic_engine = fake

    result = engine.analyze("turn off my computer")

    assert result.status == "resolved"
    assert result.candidates[0].match_type == "exact"
    assert fake.query_encoded is False


def test_semantic_threshold_validation():
    with pytest.raises(ValueError):
        Intentra(semantic=True, semantic_threshold=1.2)


def test_semantic_configuration_is_optional_by_default():
    engine = Intentra()
    engine.register("system.shutdown", ["turn off my computer"])
    result = engine.analyze("turn off my computer")
    assert result.status == "resolved"
    assert not any(step.stage == "semantic" for step in result.trace)


def test_short_input_does_not_fully_match_longer_pattern():
    engine = Intentra()
    engine.register(name="music.play", patterns=["play some music"])

    for text in ["a", "play", "mus"]:
        assert engine.analyze(text).status == "unknown"


def test_partial_phrase_is_not_a_full_confidence_match():
    engine = Intentra()
    engine.register(name="system.shutdown", patterns=["turn off my computer"])
    engine.register(name="light.off", patterns=["turn off the lights"])

    assert engine.analyze("turn off").status == "unknown"


def test_suffix_extension_is_not_treated_as_typo():
    engine = Intentra()
    engine.register(name="pc.close", patterns=["bilgisayarı kapat"])

    assert engine.analyze("bilgisayarı kapatma").status == "unknown"
    assert engine.analyze("bilgisayarı kapat").status == "resolved"


def test_single_character_typos_still_match():
    engine = Intentra()
    engine.register(name="system.shutdown", patterns=["turn off my computer"])

    for text in ["turn of my computer", "turn off my computr", "turn off my computers"]:
        result = engine.analyze(text)
        assert result.status == "resolved", text
        assert result.candidates[0].match_type == "fuzzy"


def test_reregistering_an_intent_warns_and_replaces():
    engine = Intentra()
    engine.register(name="a", patterns=["foo bar"])

    with pytest.warns(UserWarning, match="already registered"):
        engine.register(name="a", patterns=["baz qux"])

    assert engine.analyze("foo bar").status == "unknown"
    assert engine.analyze("baz qux").status == "resolved"


def test_first_registration_does_not_warn():
    import warnings

    engine = Intentra()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        engine.register(name="a", patterns=["foo bar"])


def test_package_and_project_versions_match():
    import re
    from pathlib import Path

    import intentra

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.M).group(1)
    assert intentra.__version__ == declared == "0.6.0"


def test_partial_word_prefix_does_not_match_other_intent():
    engine = Intentra()
    engine.register(name="pc.close", patterns=["bilgisayarı kapat"])
    engine.register(name="pc.open", patterns=["bilgisayarı aç"])

    assert engine.analyze("bilgisayarı kapatma").status == "unknown"


def test_missing_space_typo_still_matches():
    engine = Intentra()
    engine.register(name="system.shutdown", patterns=["turn off my computer"])

    assert engine.analyze("turnoff my computer").status == "resolved"
