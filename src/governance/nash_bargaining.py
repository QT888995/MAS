import numpy as np
from typing import Dict, List

class NashBargainingSolver:
    def __init__(self, weights: Dict[str, float] = None):
        self._w = weights or {}

    def solve(self, utilities_g: Dict[str, float],
              utilities_0: Dict[str, float]) -> float:
        product = 1.0
        for aid in utilities_g:
            w = self._w.get(aid, 1.0)
            gain = utilities_g[aid] - utilities_0.get(aid, 0.0)
            if gain <= 0:
                return -np.inf
            product *= gain ** w
        return product

    def check_ir(self, utilities_g, utilities_0) -> Dict[str, bool]:
        return {aid: utilities_g[aid] >= utilities_0.get(aid, 0.0) for aid in utilities_g}

    def welfare(self, utilities_g, conflict_intensities, lambda_e=0.5):
        w_sum = sum(self._w.get(a, 1.0) * v for a, v in utilities_g.items())
        e_sum = sum(conflict_intensities.values())
        return w_sum - lambda_e * e_sum
