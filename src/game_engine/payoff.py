import numpy as np
from typing import Dict, Tuple

class PayoffMatrix:
    def __init__(self, R, T, S, P):
        assert T > R > P > S, "Must satisfy T > R > P > S for PD structure"
        self.R, self.T, self.S, self.P = R, T, S, P
        self._mat = np.array([[[R,R],[S,T]],[[T,S],[P,P]]])

    def get(self, a1: int, a2: int) -> Tuple[float, float]:
        return float(self._mat[a1, a2, 0]), float(self._mat[a1, a2, 1])

    def scaled(self, sigma1: float, sigma2: float):
        return PayoffMatrix(self.R*sigma1, self.T*sigma1, self.S*sigma2, self.P*sigma2)

class SpatialPayoff:
    ACTION_MAP = {'cooperate': 0, 'compete': 1, 'negotiate': 0, 'concede': 0, 'escalate': 1}

    def __init__(self, base_params: Dict[str, Dict]):
        self._matrices = {}
        for rtype, params in base_params.items():
            self._matrices[rtype] = PayoffMatrix(**params)

    def compute(self, a_i, a_j, resource_type, sigma_i, sigma_j):
        mat = self._matrices[resource_type]
        idx_i = self.ACTION_MAP.get(a_i, 0)
        idx_j = self.ACTION_MAP.get(a_j, 0)
        base_i, base_j = mat.get(idx_i, idx_j)
        return sigma_i * base_i, sigma_j * base_j

    def externality(self, action_profile, resource_type):
        n_comp = sum(1 for a in action_profile if a in ('compete','escalate'))
        return -0.1 * n_comp / max(len(action_profile), 1)
