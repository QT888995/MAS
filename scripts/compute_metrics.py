#!/usr/bin/env python3
"""Compute evaluation metrics from simulation outputs."""
import json, sys, os, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.metrics import BAS, conflict_intensity, governance_effectiveness, nash_eq_gap
from src.spatial.morans import morans_I
from src.utils.io_utils import load_jsonl

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sim-results', required=True)
    parser.add_argument('--empirical-dist', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    sim = load_jsonl(args.sim_results)
    with open(args.empirical_dist) as f:
        emp = json.load(f)

    # aggregate action counts from simulation
    action_counts = {}
    for r in sim:
        for c in r.get('conflicts', []):
            for aid, act in c.get('actions', {}).items():
                action_counts[act] = action_counts.get(act, 0) + 1
    total = sum(action_counts.values()) or 1
    sim_dist = {k: v/total for k, v in action_counts.items()}

    bas = BAS({'actions': np.array(list(sim_dist.values()))},
              {'actions': np.array(list(emp.values()))})

    print(json.dumps({'BAS': round(bas, 4)}, indent=2))

if __name__ == '__main__':
    main()
