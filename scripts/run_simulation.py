#!/usr/bin/env python3
"""Main entry point for running community conflict simulation."""
import argparse, yaml, json, os, sys, logging, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.agents.cognitive_arch import CommunityAgent
from src.agents.persona_loader import generate_population
from src.agents.llm_backbone import BackboneRegistry
from src.game_engine.repeated_game import RepeatedGameEngine
from src.game_engine.payoff import SpatialPayoff
from src.spatial.grid import SpatialGrid
from src.utils.io_utils import save_jsonl, ensure_dir

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
logger = logging.getLogger('sim')

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Scenario config YAML')
    parser.add_argument('--backbone', default='gpt-4')
    parser.add_argument('--T', type=int, default=100)
    parser.add_argument('--R', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default='experiments/output')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    np.random.seed(args.seed)
    cfg = load_config(args.config)
    out_dir = ensure_dir(args.output_dir)

    logger.info(f"Scenario: {cfg['name']}, backbone: {args.backbone}, T={args.T}, seed={args.seed}")

    if not args.dry_run:
        llm = BackboneRegistry.get(args.backbone)
    else:
        llm = None

    grid = SpatialGrid(tuple(cfg['grid_shape']), cfg['cell_size'])
    for rid, rinfo in cfg['resources'].items():
        grid.add_resource(rid, rinfo['location'], rinfo['type'], rinfo['value'])

    population = generate_population(cfg, seed=args.seed)
    agents = []
    for p in population:
        a = CommunityAgent(p['id'], p, np.array(p['home_loc']), llm=llm,
                           cfg={'gamma': 0.3, 'omega': 0.7})
        for rid in grid.resources:
            a.spatial.register(rid, grid.resources[rid]['loc'], grid.resources[rid]['value'])
        agents.append(a)

    payoff_params = {rtype: {'R':3,'T':5,'S':0,'P':1} for rtype in ['green','parking','commercial','recreational']}
    payoff = SpatialPayoff(payoff_params)
    engine = RepeatedGameEngine(agents, grid, payoff, T=args.T)

    results = []
    def cb(t, r):
        results.append(r)
        if (t+1) % 10 == 0:
            logger.info(f"Round {t+1}/{args.T}, NEG={r['neg']:.4f}")

    engine.run(callback=cb)
    save_jsonl(results, os.path.join(out_dir, f"sim_{cfg['scenario']}_s{args.seed}.jsonl"))
    logger.info("Done.")

if __name__ == '__main__':
    main()
