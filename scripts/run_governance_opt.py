#!/usr/bin/env python3
"""Run Nash bargaining governance optimization."""
import argparse, yaml, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.governance.nash_bargaining import NashBargainingSolver
from src.governance.bayesian_opt import GovernanceBayesOpt
from src.governance.policy_space import PolicySpace

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-results', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--n-iter', type=int, default=100)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    with open(args.baseline_results) as f:
        baseline = json.load(f)

    ps = PolicySpace()
    bounds = ps.continuous_bounds()

    solver = NashBargainingSolver()
    optimizer = GovernanceBayesOpt(bounds, n_iterations=args.n_iter)

    def objective(policy):
        # placeholder: in real run, re-executes simulation
        return np.random.normal(4.5, 0.5)

    best_policy, best_welfare = optimizer.optimize(objective)

    with open(args.output, 'w') as f:
        json.dump({'optimal_policy': best_policy, 'welfare': best_welfare}, f, indent=2)

if __name__ == '__main__':
    main()
