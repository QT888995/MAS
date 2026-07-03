import numpy as np
from typing import Callable, Dict, List, Tuple

class GovernanceBayesOpt:
    def __init__(self, bounds: Dict[str, Tuple[float, float]],
                 n_iterations: int = 100, seed: int = 42):
        self.bounds = bounds
        self.n_iter = n_iterations
        self.rng = np.random.RandomState(seed)
        self._X, self._y = [], []

    def optimize(self, objective_fn: Callable) -> Tuple[Dict, float]:
        dims = list(self.bounds.keys())
        best_x, best_y = None, -np.inf

        for i in range(min(10, self.n_iter)):
            x = {d: self.rng.uniform(lo, hi) for d, (lo, hi) in self.bounds.items()}
            y = objective_fn(x)
            self._X.append([x[d] for d in dims])
            self._y.append(y)
            if y > best_y: best_y, best_x = y, x

        for i in range(10, self.n_iter):
            x_cand = self._acquisition_sample(dims)
            x = {d: v for d, v in zip(dims, x_cand)}
            y = objective_fn(x)
            self._X.append(x_cand)
            self._y.append(y)
            if y > best_y: best_y, best_x = y, x

        return best_x, best_y

    def _acquisition_sample(self, dims):
        mu = np.mean(self._X, axis=0)
        std = np.std(self._X, axis=0) + 1e-6
        sample = self.rng.normal(mu, std * 0.3)
        for i, d in enumerate(dims):
            lo, hi = self.bounds[d]
            sample[i] = np.clip(sample[i], lo, hi)
        return sample.tolist()
