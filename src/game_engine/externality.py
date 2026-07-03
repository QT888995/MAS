import numpy as np

class ExternalityKernel:
    def __init__(self, bandwidth=150.0):
        self.h = bandwidth

    def propagate(self, conflict_intensities: dict, cell_positions: dict,
                  adjacency_weights: np.ndarray) -> dict:
        cells = sorted(cell_positions.keys())
        n = len(cells)
        result = {}
        for j_idx, j in enumerate(cells):
            total = 0.0
            for k, ek in conflict_intensities.items():
                if k not in cell_positions: continue
                d = np.linalg.norm(
                    np.array(cell_positions[j]) - np.array(cell_positions[k]))
                w = adjacency_weights[j_idx, cells.index(k)] if k in cells else 0
                total += w * ek * np.exp(-d**2 / (2 * self.h**2))
            result[j] = total
        return result
