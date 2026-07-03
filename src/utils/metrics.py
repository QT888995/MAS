import numpy as np
from typing import Dict, List

def kl_divergence(p, q, eps=1e-10):
    p = np.array(p) + eps
    q = np.array(q) + eps
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log(p / q)))

def BAS(sim_dists: Dict[str, np.ndarray], emp_dists: Dict[str, np.ndarray]) -> float:
    kls = [kl_divergence(sim_dists[b], emp_dists[b]) for b in sim_dists]
    return 1.0 - np.mean(kls)

def conflict_intensity(actions: List[str]) -> float:
    if not actions: return 0.0
    competitive = sum(1 for a in actions if a in ('compete', 'escalate'))
    return competitive / len(actions)

def governance_effectiveness(ci_baseline: float, ci_intervention: float) -> float:
    if ci_baseline == 0: return 0.0
    return (ci_baseline - ci_intervention) / ci_baseline * 100

def nash_eq_gap(utilities: Dict[str, float], best_deviations: Dict[str, float]) -> float:
    gaps = [best_deviations[a] - utilities[a] for a in utilities]
    return float(np.mean([max(g, 0) for g in gaps]))
