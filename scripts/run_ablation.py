#!/usr/bin/env python3
"""Run ablation study across all configurations."""
import argparse, yaml, json, os, subprocess, sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ablation-config', default='configs/ablation/ablation_configs.yaml')
    parser.add_argument('--scenarios', nargs='+', default=['A','B','C'])
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(42,52)))
    parser.add_argument('--output-dir', default='experiments/ablation')
    args = parser.parse_args()

    with open(args.ablation_config) as f:
        configs = yaml.safe_load(f)['ablation_study']

    for cfg_name, cfg in configs.items():
        for sc in args.scenarios:
            for seed in args.seeds:
                print(f"Running {cfg_name} / scenario {sc} / seed {seed}")
                # In production: subprocess.run([...])

if __name__ == '__main__':
    main()
