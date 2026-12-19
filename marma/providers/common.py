from collections.abc import Sequence

from marma.errors import ConfigurationError


def ensure_dimensions(vectors: Sequence[Sequence[float]], expected: int) -> None:
    """Verify provider vectors match the configured embedding size."""
    for vector in vectors:
        if len(vector) != expected:
            raise ConfigurationError(
                f"Embedding provider returned {len(vector)} dimensions, but "
                f"MARMA_EMBEDDING_DIMENSIONS is {expected}. Set the matching size "
                "before storing vectors."
            )
