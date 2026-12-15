"""Deterministic embedding helpers.

``HashingEmbedder`` is a cheap, dependency-free bag-of-features embedder for
tests, offline evaluation, and demos. It is not a semantic model: it maps token
and trigram features into a fixed-size vector, so it only catches lexical
overlap. Use a real embedding provider when recall quality matters.
"""

import hashlib
import math
import re
from collections.abc import Sequence

_TOKEN_PATTERN = re.compile(r"\w+")
DEFAULT_HASH_DIMENSIONS = 256


def _stable_hash(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _features(text: str) -> list[str]:
    words = _TOKEN_PATTERN.findall(text.casefold())
    features = list(words)
    for word in words:
        padded = f" {word} "
        for index in range(len(padded) - 2):
            features.append(padded[index : index + 3])
    return features


class HashingEmbedder:
    """Deterministic bag-of-features embedder for offline runs."""

    def __init__(self, dimensions: int = DEFAULT_HASH_DIMENSIONS) -> None:
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for feature in _features(text):
            hashed = _stable_hash(feature)
            index = hashed % self._dimensions
            sign = 1.0 if (hashed >> 63) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]
