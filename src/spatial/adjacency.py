import numpy as np
from typing import Tuple

def queen_contiguity(shape: Tuple[int,int]) -> np.ndarray:
    rows, cols = shape
    n = rows * cols
    W = np.zeros((n, n))
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0: continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        j = nr * cols + nc
                        W[i, j] = 1.0
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return W / row_sums

def distance_matrix(positions: np.ndarray) -> np.ndarray:
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))
