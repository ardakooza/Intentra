"""Public Intentra API."""

from typing import Iterable, Union

from .core.decision import DecisionEngine
from .core.registry import IntentRegistry
from .result import IntentResult
from .engines.semantic import SemanticEngine


class Intentra:
    """A lightweight intent recognition engine for AI agents."""

    def __init__(
        self,
        fuzzy_threshold: float = 0.85,
        semantic: bool = False,
        semantic_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        semantic_threshold: float = 0.65,
    ) -> None:
        self._registry = IntentRegistry()
        semantic_engine = SemanticEngine(semantic_model) if semantic else None
        self._decision_engine = DecisionEngine(
            self._registry,
            fuzzy_threshold=fuzzy_threshold,
            semantic_engine=semantic_engine,
            semantic_threshold=semantic_threshold,
        )

    def register(
        self,
        name: str,
        patterns: Iterable[Union[str, dict]],
        priority: int = 0,
    ) -> None:
        """Register an intent, its patterns, and its tie-break priority."""
        self._registry.register(
            name=name,
            patterns=patterns,
            priority=priority,
        )

    def analyze(self, text: str) -> IntentResult:
        """Analyze text and return ranked candidates with a decision trace."""
        decision = self._decision_engine.decide(text)
        return IntentResult(
            status=decision.status,
            intent=decision.intent,
            confidence=decision.confidence,
            matched_pattern=decision.matched_pattern,
            candidates=decision.candidates,
            trace=decision.trace,
        )
