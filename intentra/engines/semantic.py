"""Optional multilingual semantic similarity engine.

The Sentence Transformers dependency and model are loaded only when semantic
matching is enabled and the first analysis requires it.
"""

from typing import Dict, List


class SemanticEngine:
    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("semantic model name must be a non-empty string")

        self.model_name = model_name
        self._model = None
        self._pattern_vectors: Dict[str, List[float]] = {}

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Semantic matching requires the optional dependency. "
                    "Install it with: pip install 'intentra[semantic]'"
                ) from exc

            self._model = SentenceTransformer(self.model_name)

        return self._model

    @staticmethod
    def _to_vector(encoded) -> List[float]:
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        # SentenceTransformer returns a single vector for a single input.
        return [float(value) for value in encoded]

    def encode_query(self, text: str) -> List[float]:
        model = self._load_model()
        encoded = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return self._to_vector(encoded)

    def similarity(
        self,
        query_vector: List[float],
        pattern: str,
    ) -> float:
        model = self._load_model()

        if pattern not in self._pattern_vectors:
            encoded = model.encode(
                pattern,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            self._pattern_vectors[pattern] = self._to_vector(encoded)

        pattern_vector = self._pattern_vectors[pattern]
        if len(query_vector) != len(pattern_vector):
            raise ValueError("semantic query and pattern embeddings have different dimensions")

        # Both vectors are L2-normalized, so their dot product is cosine similarity.
        return sum(
            left * right
            for left, right in zip(query_vector, pattern_vector)
        )
