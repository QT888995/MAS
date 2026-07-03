import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import hashlib, time

@dataclass
class MemoryEntry:
    timestamp: float
    embedding: np.ndarray
    recency: float
    importance: float
    content: str
    tags: List[str] = field(default_factory=list)

    def decay(self, t_now: float, lam: float = 0.05) -> float:
        self.recency = np.exp(-lam * (t_now - self.timestamp))
        return self.recency

class PersonaMemory:
    def __init__(self, cap=512, alpha=(0.35, 0.35, 0.30)):
        self._store: List[MemoryEntry] = []
        self._cap = cap
        self._a = np.array(alpha); self._a /= self._a.sum()

    def add(self, content, emb, importance, tags=None):
        e = MemoryEntry(time.time(), emb/(np.linalg.norm(emb)+1e-9),
                        1.0, np.clip(importance,0,1), content, tags or [])
        self._store.append(e)
        if len(self._store) > self._cap:
            self._store.sort(key=lambda m: m.recency*m.importance)
            self._store = self._store[-self._cap:]

    def retrieve(self, q_emb, k=5, t_now=None):
        if not self._store: return []
        t = t_now or time.time()
        q = q_emb/(np.linalg.norm(q_emb)+1e-9)
        scored = []
        for m in self._store:
            m.decay(t)
            sim = float(np.dot(m.embedding, q))
            s = self._a[0]*m.recency + self._a[1]*m.importance + self._a[2]*sim
            scored.append((s, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _,m in scored[:k]]

class SpatialAwareness:
    def __init__(self, home, d0=100.0, beta=1.5):
        self.home = np.array(home, dtype=np.float64)
        self.d0, self.beta = d0, beta
        self._res = {}

    def register(self, rid, loc, v):
        self._res[rid] = {'loc': np.array(loc, dtype=np.float64), 'v': v}

    def salience(self, rid):
        r = self._res.get(rid)
        if r is None: return 0.0
        d = np.linalg.norm(self.home - r['loc'])
        return r['v'] / (1.0 + d/self.d0)**self.beta

    def salience_vector(self):
        return {k: self.salience(k) for k in self._res}

class StrategicReasoning:
    def __init__(self, omega=0.7, n_samples=5):
        self.omega, self.K = omega, n_samples

    def select(self, cands, u_fn, opp_samples, emo_fn, emo):
        best_v, best_a = -np.inf, None
        for a in cands:
            eu = np.mean([u_fn(a, o) for o in opp_samples])
            phi = emo_fn(a, emo)
            v = self.omega*eu + (1-self.omega)*phi
            if v > best_v: best_v, best_a = v, a
        return best_a, best_v

class CommunityAgent:
    ACTIONS = ('compete','cooperate','negotiate','concede','escalate')
    def __init__(self, aid, persona, home, llm=None, cfg=None):
        cfg = cfg or {}
        self.id, self.persona = aid, persona
        self.memory = PersonaMemory(cfg.get('mem_cap',512))
        self.spatial = SpatialAwareness(home, cfg.get('d0',100), cfg.get('beta',1.5))
        from .emotional_state import EmotionalState
        self.emotion = EmotionalState(gamma=cfg.get('gamma',0.3))
        self.strategy = StrategicReasoning(cfg.get('omega',0.7))
        self._llm = llm
        self._log = []

    def act(self, game_state, resource_id):
        raise NotImplementedError

    def observe(self, outcome):
        self._log.append(outcome)

    def fingerprint(self):
        h = hashlib.sha256(f"{self.id}:{self.persona}".encode())
        return h.hexdigest()[:16]
