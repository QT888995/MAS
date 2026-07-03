import hashlib, json, os
from typing import Optional, List

class EmbeddingCache:
    def __init__(self, cache_dir: str):
        self._dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()

    def get(self, text: str) -> Optional[List[float]]:
        p = os.path.join(self._dir, self._key(text) + '.json')
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
        return None

    def put(self, text: str, emb: List[float]):
        p = os.path.join(self._dir, self._key(text) + '.json')
        with open(p, 'w') as f:
            json.dump(emb, f)
