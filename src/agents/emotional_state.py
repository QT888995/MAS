import numpy as np
from typing import Dict, Optional, List
import json, re

class EmotionalState:
    DIMS = ('satisfaction','frustration','anger','trust')
    def __init__(self, init=None, gamma=0.3):
        self.s = np.array(init if init is not None else [0.5,0.2,0.1,0.5])
        self.gamma = gamma
        self._hist = [self.s.copy()]

    def update(self, delta):
        self.s = (1-self.gamma)*self.s + self.gamma*np.clip(delta,0,1)
        self.s = np.clip(self.s, 0, 1)
        self._hist.append(self.s.copy())

    def as_dict(self):
        return dict(zip(self.DIMS, self.s.tolist()))

    @property
    def trajectory(self):
        return np.array(self._hist)

    def volatility(self, window=10):
        if len(self._hist) < 2: return 0.0
        t = np.array(self._hist[-window:])
        return float(np.mean(np.std(t, axis=0)))

class EmotionExtractor:
    TEMPLATE = (
        "Given the interaction outcome below, rate your emotional state "
        "on four dimensions (0-1): satisfaction, frustration, anger, trust.\n"
        "Outcome: {outcome}\n"
        "Respond ONLY as JSON: {{\"satisfaction\": ..., \"frustration\": ..., "
        "\"anger\": ..., \"trust\": ...}}"
    )
    def __init__(self, llm_client):
        self._llm = llm_client

    def extract(self, outcome_text: str) -> np.ndarray:
        prompt = self.TEMPLATE.format(outcome=outcome_text)
        raw = self._llm.complete(prompt, temperature=0.2, max_tokens=120)
        try:
            d = json.loads(raw)
            return np.array([d['satisfaction'], d['frustration'],
                             d['anger'], d['trust']])
        except (json.JSONDecodeError, KeyError):
            nums = re.findall(r'[\d.]+', raw)
            if len(nums) >= 4:
                return np.array([float(x) for x in nums[:4]])
            return np.array([0.5, 0.3, 0.2, 0.4])
