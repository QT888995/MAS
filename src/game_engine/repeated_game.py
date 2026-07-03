import numpy as np
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class RepeatedGameEngine:
    def __init__(self, agents, spatial_env, payoff_system, T=100, delta=0.95):
        self.agents = agents
        self.env = spatial_env
        self.payoff = payoff_system
        self.T, self.delta = T, delta
        self._round = 0
        self._history = []

    def identify_conflicts(self) -> List[Dict]:
        conflicts = []
        for rid, res in self.env.resources.items():
            involved = [a for a in self.agents if a.spatial.salience(rid) > 0.1]
            if len(involved) >= 2:
                conflicts.append({'resource': rid, 'type': res['type'], 'agents': involved})
        return conflicts

    def step(self) -> Dict:
        self._round += 1
        conflicts = self.identify_conflicts()
        round_results = {'round': self._round, 'conflicts': [], 'neg': 0.0}

        for c in conflicts:
            actions = {}
            for a in c['agents']:
                actions[a.id] = a.act({'round': self._round, 'resource': c['resource']}, c['resource'])

            payoffs = {}
            agent_list = c['agents']
            for i, ai in enumerate(agent_list):
                total = 0.0
                for j, aj in enumerate(agent_list):
                    if i == j: continue
                    pi, _ = self.payoff.compute(
                        actions[ai.id], actions[aj.id], c['type'],
                        ai.spatial.salience(c['resource']),
                        aj.spatial.salience(c['resource']))
                    total += pi
                payoffs[ai.id] = total / max(len(agent_list)-1, 1)

            for a in c['agents']:
                a.observe({'round': self._round, 'resource': c['resource'],
                           'action': actions[a.id], 'payoff': payoffs[a.id],
                           'all_actions': actions})

            round_results['conflicts'].append({
                'resource': c['resource'], 'actions': actions, 'payoffs': payoffs})

        neg = self._compute_neg(conflicts)
        round_results['neg'] = neg
        self._history.append(round_results)
        return round_results

    def _compute_neg(self, conflicts) -> float:
        gaps = []
        for c in conflicts:
            for a in c['agents']:
                current_u = 0.0
                best_u = -np.inf
                for alt_action in a.ACTIONS:
                    u = self.payoff.compute(alt_action, 'cooperate', c['type'],
                                           a.spatial.salience(c['resource']), 0.5)[0]
                    if u > best_u: best_u = u
                gaps.append(max(best_u - current_u, 0))
        return float(np.mean(gaps)) if gaps else 0.0

    def run(self, callback=None):
        for t in range(self.T):
            result = self.step()
            if callback: callback(t, result)
        return self._history

    @property
    def cumulative_utilities(self):
        cu = {}
        for t, rr in enumerate(self._history):
            w = self.delta ** t
            for c in rr['conflicts']:
                for aid, p in c['payoffs'].items():
                    cu[aid] = cu.get(aid, 0.0) + w * p
        return cu
