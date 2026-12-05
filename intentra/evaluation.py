"""Evaluation report for intent predictions."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

UNKNOWN = "unknown"


@dataclass(frozen=True)
class EvaluationReport:
    total: int
    correct: int
    accuracy: float
    unknown: int
    macro_f1: float
    per_intent: Dict[str, Dict[str, float]]
    confusion: Dict[str, Dict[str, int]]
    top_confusions: Tuple[Tuple[str, str, int], ...] = ()
    errors: Tuple[Dict[str, Any], ...] = field(default=())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "unknown": self.unknown,
            "macro_f1": self.macro_f1,
            "per_intent": {k: dict(v) for k, v in self.per_intent.items()},
            "confusion": {k: dict(v) for k, v in self.confusion.items()},
            "top_confusions": [
                {"expected": e, "predicted": p, "count": c}
                for e, p, c in self.top_confusions
            ],
            "errors": [dict(item) for item in self.errors],
        }

    def confusion_table(self) -> str:
        """The confusion matrix as text: rows are expected, columns predicted."""
        labels = sorted(
            set(self.confusion) | {p for row in self.confusion.values() for p in row}
        )
        if UNKNOWN in labels:
            labels.remove(UNKNOWN)
            labels.append(UNKNOWN)
        width = max([len(label) for label in labels] + [8]) + 2
        header = "expected / predicted".ljust(width) + "".join(
            str(index).rjust(6) for index in range(len(labels))
        )
        lines = [header]
        for index, label in enumerate(labels):
            row = self.confusion.get(label, {})
            lines.append(
                f"{index}: {label}".ljust(width)
                + "".join(str(row.get(other, 0)).rjust(6) for other in labels)
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        lines = [
            f"Accuracy: {self.accuracy:.2%} ({self.correct}/{self.total}), "
            f"macro F1: {self.macro_f1:.3f}, unknown: {self.unknown}",
            f"{'intent':<28}{'prec':>7}{'recall':>8}{'f1':>7}{'n':>5}",
        ]
        for name, row in self.per_intent.items():
            lines.append(
                f"{name:<28}{row['precision']:>7.2f}{row['recall']:>8.2f}"
                f"{row['f1']:>7.2f}{int(row['support']):>5}"
            )
        if self.top_confusions:
            lines.append("Most confused:")
            for expected, predicted, count in self.top_confusions:
                lines.append(f"  {expected} -> {predicted}: {count}")
        return "\n".join(lines)


def build_report(
    pairs: Sequence[Tuple[str, str]],
    predict: Callable[[str], Optional[str]],
    max_errors: int = 20,
) -> EvaluationReport:
    """Score ``predict`` on ``(text, expected_intent)`` pairs."""
    confusion: Dict[str, Counter] = defaultdict(Counter)
    errors: List[Dict[str, Any]] = []
    correct = unknown = 0

    for text, expected in pairs:
        predicted = predict(text) or UNKNOWN
        confusion[expected][predicted] += 1
        if predicted == UNKNOWN:
            unknown += 1
        if predicted == expected:
            correct += 1
        elif len(errors) < max_errors:
            errors.append({"text": text, "expected": expected, "predicted": predicted})

    intents = sorted(confusion)
    per_intent: Dict[str, Dict[str, float]] = {}
    for name in intents:
        tp = confusion[name][name]
        support = sum(confusion[name].values())
        predicted_total = sum(row[name] for row in confusion.values())
        precision = tp / predicted_total if predicted_total else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_intent[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    pairs_off = sorted(
        (
            (expected, predicted, count)
            for expected, row in confusion.items()
            for predicted, count in row.items()
            if predicted != expected
        ),
        key=lambda item: (-item[2], item[0], item[1]),
    )[:5]

    total = len(pairs)
    return EvaluationReport(
        total=total,
        correct=correct,
        accuracy=round(correct / total, 4) if total else 0.0,
        unknown=unknown,
        macro_f1=round(sum(r["f1"] for r in per_intent.values()) / len(per_intent), 4)
        if per_intent else 0.0,
        per_intent=per_intent,
        confusion={k: dict(v) for k, v in confusion.items()},
        top_confusions=tuple(pairs_off),
        errors=tuple(errors),
    )
