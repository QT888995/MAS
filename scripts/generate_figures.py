#!/usr/bin/env python3
"""Generate publication figures from experiment results."""
import json, os, argparse
import numpy as np

def plot_conflict_evolution(data, output_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        for sc_data in data:
            ax1.plot(sc_data['ci_trajectory'], label=f"Scenario {sc_data['scenario']}")
            ax2.plot(sc_data['neg_trajectory'], label=f"Scenario {sc_data['scenario']}")
        ax1.set_xlabel('Round'); ax1.set_ylabel('CI'); ax1.legend()
        ax2.set_xlabel('Round'); ax2.set_ylabel('NEG'); ax2.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    except ImportError:
        print("matplotlib not available")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='experiments/baseline')
    parser.add_argument('--output-dir', default='eval/figures')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data = []
    for sc in ['A','B','C']:
        path = os.path.join(args.results_dir, f'results_{sc}.json')
        if os.path.exists(path):
            with open(path) as f:
                runs = json.load(f)
                data.append(runs[0])

    if data:
        plot_conflict_evolution(data, os.path.join(args.output_dir, 'conflict_evolution.pdf'))

if __name__ == '__main__':
    main()
