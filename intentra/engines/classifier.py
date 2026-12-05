"""Small trainable intent classifier (pure Python, no extra dependencies).

A multinomial logistic regression trained with SGD on word and character
n-gram features. It is used as a fallback when no registered pattern matches.
"""

import json
import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from ..core.normalizer import normalize
from ..core.stem import stem_tr

Dataset = Union[str, Mapping[str, Iterable[str]], Iterable[Mapping[str, str]]]


def _features(text: str) -> Dict[str, float]:
    words = normalize(text).split()
    feats: Dict[str, float] = {}
    for word in words:
        feats["w:" + word] = feats.get("w:" + word, 0.0) + 1.0
        stem = stem_tr(word)
        if stem != word:
            feats["s:" + stem] = feats.get("s:" + stem, 0.0) + 1.0
        padded = f"^{word}$"
        for size in (3, 4):
            for i in range(len(padded) - size + 1):
                key = "c:" + padded[i:i + size]
                feats[key] = feats.get(key, 0.0) + 0.5
    for left, right in zip(words, words[1:]):
        feats["b:" + left + " " + right] = 1.0
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}


def load_dataset(dataset: Dataset, min_intents: int = 2) -> List[Tuple[str, str]]:
    """Return ``(text, intent)`` pairs from a path, mapping or list.

    Accepted shapes: ``{"intent": ["text", ...]}``,
    ``[{"text": "...", "intent": "..."}]`` or a path to a JSON file of either.
    """
    if isinstance(dataset, str):
        with open(dataset, encoding="utf-8") as handle:
            dataset = json.load(handle)

    pairs: List[Tuple[str, str]] = []
    if isinstance(dataset, Mapping):
        if "intents" in dataset and isinstance(dataset["intents"], (list, Mapping)):
            return load_dataset(dataset["intents"], min_intents)
        for intent, texts in dataset.items():
            if isinstance(texts, str):
                raise TypeError("dataset examples must be a list of strings")
            pairs.extend((str(text), str(intent)) for text in texts)
    else:
        for item in dataset:
            if not isinstance(item, Mapping) or "text" not in item or "intent" not in item:
                raise TypeError("each dataset item needs 'text' and 'intent' keys")
            pairs.append((str(item["text"]), str(item["intent"])))

    pairs = [(text, intent) for text, intent in pairs if normalize(text)]
    if not pairs:
        raise ValueError("dataset has no usable examples")
    if len({intent for _, intent in pairs}) < min_intents:
        raise ValueError(
            f"dataset needs examples for at least {min_intents} "
            + ("intent" if min_intents == 1 else "intents")
        )
    return pairs


class IntentClassifier:
    def __init__(self) -> None:
        self.weights: Dict[str, Dict[str, float]] = {}
        self.bias: Dict[str, float] = {}
        self.trained_examples = 0

    @property
    def intents(self) -> Tuple[str, ...]:
        return tuple(self.bias)

    def train(
        self,
        pairs: List[Tuple[str, str]],
        epochs: int = 10,
        learning_rate: float = 0.5,
        seed: int = 0,
    ) -> Dict[str, Any]:
        intents = sorted({intent for _, intent in pairs})
        self.weights = {intent: {} for intent in intents}
        self.bias = {intent: 0.0 for intent in intents}
        data = [(_features(text), intent) for text, intent in pairs]
        rng = random.Random(seed)

        loss = 0.0
        for _ in range(epochs):
            rng.shuffle(data)
            loss = 0.0
            for feats, target in data:
                probs = self._softmax(self._scores(feats))
                loss -= math.log(max(probs[target], 1e-12))
                for intent in intents:
                    error = probs[intent] - (1.0 if intent == target else 0.0)
                    if error == 0.0:
                        continue
                    row = self.weights[intent]
                    for key, value in feats.items():
                        row[key] = row.get(key, 0.0) - learning_rate * error * value
                    self.bias[intent] -= learning_rate * error * 0.1
        self.trained_examples = len(data)

        correct = 0
        for feats, target in data:
            scores = self._scores(feats)
            if max(scores, key=lambda key: scores[key]) == target:
                correct += 1
        return {
            "examples": len(data),
            "intents": len(intents),
            "epochs": epochs,
            "loss": round(loss / len(data), 4),
            "accuracy": round(correct / len(data), 4),
        }

    def _scores(self, feats: Dict[str, float]) -> Dict[str, float]:
        return {
            intent: self.bias[intent]
            + sum(row.get(key, 0.0) * value for key, value in feats.items())
            for intent, row in self.weights.items()
        }

    @staticmethod
    def _softmax(scores: Dict[str, float]) -> Dict[str, float]:
        peak = max(scores.values())
        exps = {k: math.exp(v - peak) for k, v in scores.items()}
        total = sum(exps.values())
        return {k: v / total for k, v in exps.items()}

    def predict(self, text: str) -> List[Tuple[str, float]]:
        """All intents with their probabilities, best first."""
        if not self.weights:
            raise RuntimeError("the classifier has not been trained")
        feats = _features(text)
        if not feats:
            return []
        probs = self._softmax(self._scores(feats))
        return sorted(probs.items(), key=lambda item: item[1], reverse=True)

    def to_dict(self) -> Dict[str, Any]:
        return {"weights": self.weights, "bias": self.bias, "examples": self.trained_examples}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IntentClassifier":
        model = cls()
        model.weights = {k: dict(v) for k, v in data["weights"].items()}
        model.bias = dict(data["bias"])
        model.trained_examples = int(data.get("examples", 0))
        return model

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "IntentClassifier":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
