import numpy as np
from numpy.typing import NDArray


def cosine_similarities(
    matrix: NDArray[np.float32], query: NDArray[np.float32]
) -> NDArray[np.float32]:
    query_norm = float(np.linalg.norm(query))
    if matrix.shape[0] == 0 or query_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0.0] = 1.0
    return np.asarray((matrix @ query) / (norms * query_norm), dtype=np.float32)
