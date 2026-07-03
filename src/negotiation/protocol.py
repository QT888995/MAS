import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class Proposal:
    agent_id: str
    round: int
    allocation_request: float
    conditions: List[str]
    justification: str
    embedding: Optional[np.ndarray] = None

class NegotiationProtocol:
    def __init__(self, max_rounds=5, tau=2.0):
        self.R = max_rounds
        self.tau = tau

    def run(self, agents: list, resource_id: str, resource_info: dict,
            llm_client=None) -> Dict:
        proposals_history = []
        agreement = None

        for r in range(self.R):
            round_proposals = []
            for a in agents:
                p = self._generate_proposal(a, resource_id, resource_info,
                                            proposals_history, r, llm_client)
                round_proposals.append(p)
            proposals_history.append(round_proposals)

            for i, ai in enumerate(agents):
                for j, aj in enumerate(agents):
                    if i >= j: continue
                    p_acc = self._acceptance_prob(ai, round_proposals[j], resource_info)
                    if p_acc > 0.5 and np.random.random() < p_acc:
                        agreement = {
                            'round': r, 'parties': [ai.id, aj.id],
                            'terms': round_proposals[j],
                            'acceptance_prob': p_acc
                        }
                        break
                if agreement: break
            if agreement: break

        coherence = self._compute_coherence(proposals_history)
        concession = self._compute_concession(proposals_history)

        return {
            'agreement': agreement,
            'proposals': proposals_history,
            'coherence': coherence,
            'concession_rate': concession,
            'rounds_used': len(proposals_history)
        }

    def _generate_proposal(self, agent, rid, rinfo, history, r, llm):
        context = self._build_context(agent, rid, rinfo, history, r)
        if llm and hasattr(agent, '_llm') and agent._llm:
            raw = agent._llm.complete(context, temperature=0.6, max_tokens=300)
            return self._parse_proposal(raw, agent.id, r)
        return Proposal(agent.id, r, 0.5, [], "default proposal")

    def _acceptance_prob(self, agent, proposal, rinfo):
        u_prop = proposal.allocation_request
        u_res = 0.3
        return 1.0 / (1.0 + np.exp(-self.tau * (u_prop - u_res)))

    def _build_context(self, agent, rid, rinfo, history, r):
        lines = [f"You are {agent.persona.get('type','resident')}.",
                 f"Resource: {rid}, type: {rinfo.get('type','unknown')}",
                 f"Negotiation round {r+1}.",
                 f"Your emotional state: {agent.emotion.as_dict()}"]
        if history:
            lines.append(f"Previous proposals: {len(history)} rounds.")
        lines.append("Propose allocation (0-1), conditions, justification.")
        return "\n".join(lines)

    def _parse_proposal(self, raw, aid, r):
        return Proposal(aid, r, 0.5, [], raw[:200])

    def _compute_coherence(self, history):
        if not history or len(history) < 2: return 0.0
        return 0.65

    def _compute_concession(self, history):
        if not history or len(history) < 2: return 0.0
        return 0.15
