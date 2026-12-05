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

    # Without negation handling, "kapatma" is simply a different word.
    plain = Intentra(negation=False)
    plain.register(name="pc.close", patterns=["bilgisayarı kapat"])
    assert plain.analyze("bilgisayarı kapatma").status == "unknown"

    # With negation handling (the default) it is recognized as a negation.
    assert engine.analyze("bilgisayarı kapatma").status == "negated"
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
    assert intentra.__version__ == declared


def test_partial_word_prefix_does_not_match_other_intent():
    engine = Intentra()
    engine.register(name="pc.close", patterns=["bilgisayarı kapat"])
    engine.register(name="pc.open", patterns=["bilgisayarı aç"])

    result = engine.analyze("bilgisayarı kapatma")
    assert result.status == "negated"
    assert [item.intent for item in result.negations] == ["pc.close"]

    plain = Intentra(negation=False)
    plain.register(name="pc.close", patterns=["bilgisayarı kapat"])
    plain.register(name="pc.open", patterns=["bilgisayarı aç"])
    assert plain.analyze("bilgisayarı kapatma").status == "unknown"


def test_missing_space_typo_still_matches():
    engine = Intentra()
    engine.register(name="system.shutdown", patterns=["turn off my computer"])

    assert engine.analyze("turnoff my computer").status == "resolved"


# --- Negation detection -----------------------------------------------------


def shutdown_engine(**kwargs):
    engine = Intentra(**kwargs)
    engine.register("system.shutdown", ["turn off my computer"])
    engine.register("system.lock", ["lock my computer"])
    engine.register("light.off", ["turn off the lights"])
    return engine


@pytest.mark.parametrize(
    "text, cue",
    [
        ("Don't turn off my computer", "don t"),
        ("dont turn off my computer", "dont"),
        ("please do not turn off my computer", "do not"),
        ("I don't want to turn off my computer", "don t"),
        ("never turn off my computer", "never"),
        ("Do NOT turn off my computer!", "do not"),
    ],
)
def test_english_negation_is_not_resolved(text, cue):
    result = shutdown_engine().analyze(text)

    assert result.status == "negated"
    assert result.intent is None
    assert result.negated is True
    assert [item.intent for item in result.negations] == ["system.shutdown"]
    assert result.negations[0].negation_cue == cue
    assert result.negations[0].negated is True


def test_affirmative_input_is_not_negated():
    result = shutdown_engine().analyze("turn off my computer")

    assert result.status == "resolved"
    assert result.negated is False
    assert result.negations == ()


def test_negation_only_affects_its_own_clause():
    engine = shutdown_engine()

    for text in [
        "Don't lock my computer and turn off the lights",
        "don't lock my computer but turn off the lights",
        "Don't lock my computer, turn off the lights",
    ]:
        result = engine.analyze(text)
        assert result.status == "resolved", text
        assert result.intent == "light.off", text
        assert [item.intent for item in result.negations] == ["system.lock"], text


def test_negation_cue_in_an_earlier_clause_does_not_leak():
    engine = shutdown_engine()

    for text in [
        "never mind, turn off my computer",
        "I did not say that, turn off my computer",
    ]:
        result = engine.analyze(text)
        assert result.status == "resolved", text
        assert result.negations == (), text


def test_an_affirmative_occurrence_keeps_the_intent():
    result = shutdown_engine().analyze(
        "don't turn off my computer, I said turn off my computer"
    )

    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.negations == ()


def test_negation_applies_to_fuzzy_matches():
    result = shutdown_engine().analyze("Don't turn of my computer")

    assert result.status == "negated"
    assert result.negations[0].match_type == "fuzzy"


def test_pattern_that_contains_a_negation_still_matches():
    engine = Intentra()
    engine.register("focus.dnd", ["do not disturb"])

    result = engine.analyze("please do not disturb me")

    assert result.status == "resolved"
    assert result.intent == "focus.dnd"


def test_negation_can_be_disabled():
    result = shutdown_engine(negation=False).analyze("Don't turn off my computer")

    assert result.status == "resolved"
    assert result.intent == "system.shutdown"
    assert result.negations == ()


def test_custom_negation_cues():
    engine = Intentra(negation_cues=["no way"])
    engine.register("a", ["turn off my computer"])

    assert engine.analyze("no way turn off my computer").status == "negated"
    assert Intentra().analyze("no way turn off my computer").status == "unknown"


def test_invalid_negation_options():
    with pytest.raises(TypeError):
        Intentra(negation="yes")
    with pytest.raises(TypeError):
        Intentra(negation_cues="never")


@pytest.mark.parametrize(
    "text",
    [
        "bilgisayarı kapatma",
        "bilgisayarı kapatmayın",
        "bilgisayarı kapatmıyorum",
        "sakın bilgisayarı kapat",
        "asla bilgisayarı kapat",
    ],
)
def test_turkish_negation(text):
    engine = Intentra()
    engine.register("pc.close", ["bilgisayarı kapat"])

    result = engine.analyze(text)

    assert result.status == "negated"
    assert result.negations[0].intent == "pc.close"


def test_turkish_affirmative_is_not_negated():
    engine = Intentra()
    engine.register("pc.close", ["bilgisayarı kapat"])

    assert engine.analyze("lütfen bilgisayarı kapat").status == "resolved"


def test_single_word_pattern_is_not_suffix_negated():
    engine = Intentra()
    engine.register("fruit", ["al"])

    assert engine.analyze("alma").status == "unknown"


def test_negation_in_json_and_explain():
    result = shutdown_engine().analyze("Don't turn off my computer")

    payload = json.loads(result.to_json())
    assert payload["status"] == "negated"
    assert payload["negations"][0]["intent"] == "system.shutdown"
    assert payload["negations"][0]["negation_cue"] == "don t"
    assert any(
        step["stage"] == "negation" and step["action"] == "detected"
        for step in payload["trace"]
    )
    assert "Negated 'turn off my computer' for system.shutdown" in result.explain()
    assert "Every matching intent is negated" in result.explain()


def test_semantic_match_is_negated_in_a_single_clause_sentence():
    engine = Intentra(semantic=True, semantic_threshold=0.65)
    engine.register("environment.increase_temperature", ["increase the room temperature"])
    engine._decision_engine.semantic_engine = FakeSemanticEngine(
        {"increase the room temperature": 0.82}
    )

    assert engine.analyze("I am not freezing in here").status == "negated"
    assert engine.analyze("I am freezing in here").status == "resolved"
    # With several clauses the position of the match is unknown: stay affirmative.
    assert engine.analyze("not now, I am freezing in here").status == "resolved"


# --- Entity and slot extraction ---------------------------------------------


def call_engine():
    engine = Intentra()
    engine.register("call", ["call {contact}", "phone {contact}"])
    return engine


def test_slot_extracts_free_text_entity():
    result = call_engine().analyze("Call my mom")

    assert result.status == "resolved"
    assert result.intent == "call"
    assert result.entities == {"contact": "my mom"}
    assert result.confidence == 1.0
    assert result.candidates[0].entities == {"contact": "my mom"}


def test_entity_keeps_original_case_and_inner_punctuation():
    engine = call_engine()

    assert engine.analyze("CALL Ayşe's phone, please!").entities == {
        "contact": "Ayşe's phone"
    }
    assert engine.analyze("call Dr. John Smith, please").entities == {
        "contact": "Dr. John Smith"
    }


def test_trailing_slot_stops_at_clause_end_and_politeness():
    engine = call_engine()

    assert engine.analyze("call mom please").entities == {"contact": "mom"}
    assert engine.analyze("Call Bob. Turn off the lights").entities == {"contact": "Bob"}
    assert engine.analyze("call mom and turn off the lights").entities == {"contact": "mom"}
    assert engine.analyze("Hey, call mom").entities == {"contact": "mom"}


def test_slot_must_be_filled():
    engine = call_engine()

    for text in ["call", "call please", "call, mom", "what time is it"]:
        assert engine.analyze(text).status == "unknown", text


def test_number_slot_returns_an_int():
    engine = Intentra()
    engine.register("timer.set", ["set a timer for {minutes:number} minutes"])

    result = engine.analyze("Set a timer for 15 minutes please")
    assert result.entities == {"minutes": 15}
    assert isinstance(result.entities["minutes"], int)

    assert engine.analyze("set a timer for ten minutes").status == "unknown"
    assert engine.analyze("set a timer for " + "9" * 500 + " minutes").status == "unknown"


def test_word_slot_and_slot_in_the_middle():
    engine = Intentra()
    engine.register("message.send", ["send {message} to {person:word}"])

    result = engine.analyze("Send I am late to Ali")

    assert result.entities == {"message": "I am late", "person": "Ali"}
    assert engine.analyze("send hello to").status == "unknown"


def test_registered_entity_returns_canonical_value():
    engine = Intentra()
    engine.register_entity(
        "room",
        {"living_room": ["living room", "salon"], "kitchen": ["kitchen"]},
    )
    engine.register("light.off", ["turn off the {room:room} lights"])

    assert engine.analyze("turn off the living room lights").entities == {
        "room": "living_room"
    }
    assert engine.analyze("Turn off the SALON lights").entities == {"room": "living_room"}
    assert engine.analyze("turn off the kitchen lights").entities == {"room": "kitchen"}
    assert engine.analyze("turn off the garage lights").status == "unknown"


def test_registered_entity_accepts_a_plain_list():
    engine = Intentra()
    engine.register_entity("color", ["red", "dark blue"])
    engine.register("paint", ["paint it {color:color}"])

    assert engine.analyze("paint it dark blue").entities == {"color": "dark blue"}


def test_entities_are_empty_without_slots_and_when_not_resolved():
    plain = make_engine().analyze("turn off my computer")
    assert plain.entities == {}

    engine = call_engine()
    engine.register("call.other", ["call {person}"])
    ambiguous = engine.analyze("call mom")
    assert ambiguous.status == "ambiguous"
    assert ambiguous.entities == {}
    assert engine.analyze("what time is it").entities == {}


def test_negated_match_keeps_its_entities():
    result = call_engine().analyze("Don't call my mom")

    assert result.status == "negated"
    assert result.entities == {}
    assert result.negations[0].entities == {"contact": "my mom"}


def test_clause_negation_does_not_affect_a_slot_in_another_clause():
    result = call_engine().analyze("don't turn off the lights, call my mom")

    assert result.status == "resolved"
    assert result.entities == {"contact": "my mom"}


def test_entities_in_json_trace_and_explain():
    result = call_engine().analyze("Call my mom")

    payload = json.loads(result.to_json())
    assert payload["entities"] == {"contact": "my mom"}
    assert payload["candidates"][0]["entities"] == {"contact": "my mom"}
    assert any(
        step["stage"] == "entities" and step["action"] == "extracted"
        for step in payload["trace"]
    )
    assert "Entities for call: contact='my mom'" in result.explain()


def test_slot_patterns_work_with_weights_and_priority():
    engine = Intentra()
    engine.register("call", [{"value": "call {contact}", "weight": 0.9}])
    engine.register("video", ["call {contact}"], priority=1)

    result = engine.analyze("call mom")

    assert result.intent == "video"
    assert [item.intent for item in result.candidates] == ["video", "call"]
    assert result.candidates[1].confidence == 0.9


def test_slot_patterns_are_not_sent_to_the_semantic_engine():
    engine = Intentra(semantic=True)
    engine.register("call", ["call {contact}"])
    fake = FakeSemanticEngine({})
    engine._decision_engine.semantic_engine = fake

    assert engine.analyze("ring my mother").status == "unknown"
    assert fake.query_encoded is False


@pytest.mark.parametrize(
    "pattern",
    [
        "call {",
        "call {}",
        "call }",
        "{contact}",
        "call {a} {a}",
        "call {a} {b}",
        "call {a:unknown_type}",
    ],
)
def test_invalid_slot_patterns_are_rejected(pattern):
    with pytest.raises(ValueError):
        Intentra().register("x", [pattern])


def test_entity_registration_validation():
    engine = Intentra()

    with pytest.raises(ValueError):
        engine.register_entity("bad name", ["a"])
    with pytest.raises(ValueError):
        engine.register_entity("text", ["a"])
    with pytest.raises(ValueError):
        engine.register_entity("empty", [])
    with pytest.raises(ValueError):
        engine.register_entity("empty", ["  !! "])
    with pytest.raises(TypeError):
        engine.register_entity("room", "kitchen")
    with pytest.raises(TypeError):
        engine.register_entity("room", {"kitchen": "cooking room"})
    with pytest.raises(ValueError):
        engine.register_entity("room", {"a": ["shared"], "b": ["shared"]})


def test_reregistering_an_entity_warns():
    engine = Intentra()
    engine.register_entity("room", ["kitchen"])

    with pytest.warns(UserWarning, match="already registered"):
        engine.register_entity("room", ["garage"])


def test_parse_text_aligns_words_and_falls_back_safely():
    from intentra.core.normalizer import parse_text

    aligned = parse_text("Call Ayşe's phone, please")
    assert aligned.aligned is True
    assert aligned.span_text(1, 4) == "Ayşe's phone"

    # "⑴" normalizes to a separate word, so words cannot be aligned to the
    # original text; slots then fall back to the normalized words.
    misaligned = parse_text("call a⑴b")
    assert misaligned.aligned is False
    engine = call_engine()
    assert engine.analyze("call a⑴b").entities == {"contact": "a 1 b"}


def test_slot_matching_handles_long_input():
    engine = Intentra()
    engine.register("call", ["call {contact}"])

    result = engine.analyze(" ".join(["word"] * 3000) + " call mom")

    assert result.entities == {"contact": "mom"}


# --- Multi-intent detection -------------------------------------------------

from intentra import Context


def home_engine():
    engine = Intentra()
    engine.register("system.lockdown", ["lock my computer"])
    engine.register("environment.lights_off", ["turn off the lights"])
    engine.register("music.play", ["play some music"])
    return engine


def test_two_intents_in_one_sentence():
    result = home_engine().analyze_all("Lock my computer and turn off the lights.")

    assert result.status == "multi"
    assert result.intents == ["system.lockdown", "environment.lights_off"]
    assert [segment.text for segment in result.segments] == [
        "Lock my computer",
        "turn off the lights",
    ]
    assert [item.intent for item in result.results] == result.intents


@pytest.mark.parametrize(
    "text",
    [
        "lock my computer and turn off the lights",
        "lock my computer, turn off the lights",
        "lock my computer; turn off the lights",
        "lock my computer then turn off the lights",
        "lock my computer, and then turn off the lights",
        "lock my computer - turn off the lights",
        "Lock my computer. Turn off the lights.",
        "lock my computer but also turn off the lights",
    ],
)
def test_clause_separators(text):
    result = home_engine().analyze_all(text)

    assert result.status == "multi", text
    assert result.intents == ["system.lockdown", "environment.lights_off"], text


def test_turkish_conjunctions():
    engine = Intentra()
    engine.register("pc.kilitle", ["bilgisayarı kilitle"])
    engine.register("isik.kapat", ["ışıkları kapat"])

    for text in [
        "bilgisayarı kilitle ve ışıkları kapat",
        "bilgisayarı kilitle sonra ışıkları kapat",
        "bilgisayarı kilitle, ışıkları kapat",
    ]:
        assert engine.analyze_all(text).intents == ["pc.kilitle", "isik.kapat"], text


def test_three_intents_keep_their_order():
    result = home_engine().analyze_all(
        "play some music, lock my computer and turn off the lights"
    )

    assert result.status == "multi"
    assert result.intents == [
        "music.play",
        "system.lockdown",
        "environment.lights_off",
    ]


def test_single_intent_is_resolved_like_analyze():
    engine = home_engine()
    multi = engine.analyze_all("please lock my computer")
    single = engine.analyze("please lock my computer")

    assert multi.status == "resolved"
    assert multi.intents == [single.intent]
    assert multi.results[0].confidence == single.confidence


def test_unknown_and_empty_input():
    engine = home_engine()

    unknown = engine.analyze_all("what is the weather")
    assert unknown.status == "unknown"
    assert unknown.intents == []
    assert len(unknown.segments) == 1

    for text in ["", "   ", "...", "and"]:
        empty = engine.analyze_all(text)
        assert empty.status == "unknown"
        assert empty.segments == ()
        assert empty.explain() == "No clauses were found."


def test_analyze_all_rejects_non_strings():
    with pytest.raises(TypeError):
        home_engine().analyze_all(None)


def test_unknown_clauses_are_kept_but_not_counted():
    result = home_engine().analyze_all("lock my computer and tell me a joke")

    assert result.status == "resolved"
    assert result.intents == ["system.lockdown"]
    assert [segment.result.status for segment in result.segments] == ["resolved", "unknown"]


def test_negation_is_scoped_to_its_clause():
    result = home_engine().analyze_all("Don't lock my computer and turn off the lights")

    assert result.status == "resolved"
    assert result.intents == ["environment.lights_off"]
    assert result.negated is True
    assert [item.intent for item in result.negations] == ["system.lockdown"]


def test_all_clauses_negated():
    result = home_engine().analyze_all("don't lock my computer and never turn off the lights")

    assert result.status == "negated"
    assert result.intents == []
    assert len(result.negations) == 2


def test_ambiguous_clause_status():
    engine = home_engine()
    engine.register("system.other", ["lock my computer"])

    result = engine.analyze_all("lock my computer")

    assert result.status == "ambiguous"
    assert result.intents == []


def test_patterns_with_joining_words_or_commas_are_not_split():
    engine = home_engine()
    engine.register("music.rock", ["rock and roll"])
    engine.register("system.shutdown", ["turn off my computer"])

    result = engine.analyze_all("rock and roll and lock my computer")
    assert result.intents == ["music.rock", "system.lockdown"]

    result = engine.analyze_all("turn off, my computer")
    assert result.status == "resolved"
    assert result.intents == ["system.shutdown"]


def test_entities_are_extracted_per_clause():
    engine = Intentra()
    engine.register("call", ["call {contact}"])
    engine.register("timer.set", ["set a timer for {minutes:number} minutes"])

    result = engine.analyze_all("Call my mom and set a timer for 10 minutes")

    assert result.intents == ["call", "timer.set"]
    assert [item.entities for item in result.results] == [
        {"contact": "my mom"},
        {"minutes": 10},
    ]


def test_multi_intent_json_and_explain():
    result = home_engine().analyze_all("Lock my computer and turn off the lights.")

    payload = json.loads(result.to_json())
    assert payload["status"] == "multi"
    assert payload["intents"] == ["system.lockdown", "environment.lights_off"]
    assert payload["segments"][1]["text"] == "turn off the lights"
    assert payload["segments"][1]["intent"] == "environment.lights_off"
    assert result.to_dict() == payload

    text = result.explain()
    assert "Intents: system.lockdown, environment.lights_off" in text
    assert "Clause 2 'turn off the lights': resolved -> environment.lights_off" in text


def test_analyze_is_unchanged_by_multi_intent_support():
    result = home_engine().analyze("Lock my computer and turn off the lights.")

    assert result.status == "ambiguous"


# --- Context awareness ------------------------------------------------------


def phone_engine():
    engine = Intentra()
    engine.register(
        "call",
        ["call {contact}"],
        follow_ups=["her {kind} number", "his {kind} number", "the {kind} number"],
    )
    engine.register("lights.off", ["turn off the lights"])
    return engine


def test_follow_up_completes_the_previous_intent():
    engine = phone_engine()
    context = Context()

    first = engine.analyze("Call my mom", context=context)
    assert first.entities == {"contact": "my mom"}
    assert first.follow_up is False

    second = engine.analyze("Her personal number", context=context)
    assert second.status == "resolved"
    assert second.intent == "call"
    assert second.follow_up is True
    assert second.entities == {"contact": "my mom", "kind": "personal"}
    assert second.matched_pattern == "her {kind} number"
    assert second.candidates[0].from_context is True
    assert context.intent == "call"
    assert context.entities == {"contact": "my mom", "kind": "personal"}


def test_follow_up_needs_a_context():
    assert phone_engine().analyze("Her personal number").status == "unknown"


def test_follow_up_only_applies_to_the_active_intent():
    engine = phone_engine()
    context = Context()

    engine.analyze("turn off the lights", context=context)

    assert engine.analyze("her personal number", context=context).status == "unknown"


def test_new_intent_takes_precedence_over_follow_up():
    engine = phone_engine()
    context = Context()
    engine.analyze("call my mom", context=context)

    result = engine.analyze("turn off the lights", context=context)

    assert result.intent == "lights.off"
    assert result.follow_up is False
    assert context.intent == "lights.off"
    assert context.entities == {}


def test_follow_up_entity_overrides_carried_value():
    engine = phone_engine()
    context = Context()
    engine.analyze("call my mom", context=context)
    engine.analyze("her personal number", context=context)

    result = engine.analyze("the work number", context=context)

    assert result.entities == {"contact": "my mom", "kind": "work"}


def test_context_expires_after_max_turns():
    engine = phone_engine()

    context = Context(max_turns=2)
    engine.analyze("call my mom", context=context)
    engine.analyze("blah blah", context=context)
    assert engine.analyze("her work number", context=context).status == "resolved"

    context = Context(max_turns=2)
    engine.analyze("call my mom", context=context)
    engine.analyze("blah blah", context=context)
    engine.analyze("blah blah", context=context)
    assert context.intent is None
    assert engine.analyze("her work number", context=context).status == "unknown"


def test_follow_up_keeps_the_conversation_active():
    engine = phone_engine()
    context = Context(max_turns=2)
    engine.analyze("call my mom", context=context)

    for _ in range(4):
        assert engine.analyze("the work number", context=context).follow_up is True


def test_negated_follow_up_is_not_resolved():
    engine = phone_engine()
    context = Context()
    engine.analyze("call my mom", context=context)

    result = engine.analyze("not her personal number", context=context)

    assert result.status == "negated"
    assert result.negations[0].intent == "call"
    assert context.intent == "call"


def test_context_history_and_reset():
    engine = phone_engine()
    context = Context(history_size=2)
    engine.analyze("call my mom", context=context)
    engine.analyze("her personal number", context=context)
    engine.analyze("blah", context=context)

    assert [turn.text for turn in context.history] == ["her personal number", "blah"]
    assert context.history[0].follow_up is True
    assert context.history[1].status == "unknown"
    assert context.to_dict()["intent"] == "call"

    context.reset()
    assert context.intent is None
    assert context.entities == {}
    assert context.history == ()
    assert engine.analyze("her personal number", context=context).status == "unknown"


def test_context_entities_are_copies():
    engine = phone_engine()
    context = Context()
    engine.analyze("call my mom", context=context)

    context.entities["contact"] = "changed"

    assert context.entities == {"contact": "my mom"}


def test_context_validation():
    with pytest.raises(ValueError):
        Context(max_turns=0)
    with pytest.raises(TypeError):
        Context(max_turns=True)
    with pytest.raises(TypeError):
        Context(history_size="3")
    with pytest.raises(TypeError):
        phone_engine().analyze("call mom", context="session-1")
    with pytest.raises(TypeError):
        phone_engine().analyze_all("call mom", context={})


def test_follow_up_trace_json_and_explain():
    engine = phone_engine()
    context = Context()
    engine.analyze("call my mom", context=context)

    result = engine.analyze("Her personal number", context=context)

    payload = json.loads(result.to_json())
    assert payload["follow_up"] is True
    assert payload["entities"] == {"contact": "my mom", "kind": "personal"}
    assert payload["candidates"][0]["from_context"] is True
    assert any(
        step["stage"] == "context" and step["action"] == "follow_up_matched"
        for step in payload["trace"]
    )
    assert "Follow-up of call" in result.explain()


def test_follow_up_validation_and_reregistration():
    engine = Intentra()

    with pytest.raises(TypeError):
        engine.register("call", ["call {contact}"], follow_ups="her number")
    with pytest.raises(ValueError):
        engine.register("call", ["call {contact}"], follow_ups=["her {x:nope} number"])

    engine.register("call", ["call {contact}"], follow_ups=["her number"])
    with pytest.warns(UserWarning, match="already registered"):
        engine.register("call", ["call {contact}"])

    context = Context()
    engine.analyze("call mom", context=context)
    assert engine.analyze("her number", context=context).status == "unknown"


def test_intents_without_follow_ups_work_with_a_context():
    engine = home_engine()
    context = Context()

    assert engine.analyze("lock my computer", context=context).status == "resolved"
    assert engine.analyze("and then?", context=context).status == "unknown"


def test_context_with_multi_intent_counts_each_clause_as_a_turn():
    engine = phone_engine()
    context = Context()

    result = engine.analyze_all("call my mom and her personal number", context=context)

    assert result.status == "multi"
    assert result.intents == ["call", "call"]
    assert result.results[1].follow_up is True
    assert result.results[1].entities == {"contact": "my mom", "kind": "personal"}
    assert "[follow-up]" in result.explain()
    assert len(context.history) == 2


def test_follow_up_patterns_are_not_split_by_multi_intent():
    engine = Intentra()
    engine.register("call", ["call {contact}"], follow_ups=["mom and dad"])
    context = Context()
    engine.analyze("call someone", context=context)

    result = engine.analyze_all("mom and dad", context=context)

    assert [segment.text for segment in result.segments] == ["mom and dad"]
    assert result.status == "resolved"
