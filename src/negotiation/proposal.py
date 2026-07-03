import numpy as np
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Proposal:
    agent_id: str
    round_num: int
    allocation: float
    conditions: List[str]
    justification: str
    embedding: Optional[np.ndarray] = None

class ProposalEvaluator:
    def __init__(self, embed_fn=None):
        self._embed = embed_fn

    def semantic_similarity(self, p1: Proposal, p2: Proposal) -> float:
        if p1.embedding is not None and p2.embedding is not None:
            return float(np.dot(p1.embedding, p2.embedding) /
                        (np.linalg.norm(p1.embedding)*np.linalg.norm(p2.embedding)+1e-9))
        return 0.0

    def concession_rate(self, proposals: List[Proposal]) -> float:
        if len(proposals) < 2: return 0.0
        return (proposals[0].allocation - proposals[-1].allocation) / (proposals[0].allocation + 1e-9)
