import json, os, gzip
from typing import List, Dict, Any

def save_jsonl(records: List[Dict], path: str, compress=False):
    opener = gzip.open if compress else open
    mode = 'wt' if compress else 'w'
    with opener(path, mode) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def load_jsonl(path: str) -> List[Dict]:
    opener = gzip.open if path.endswith('.gz') else open
    mode = 'rt' if path.endswith('.gz') else 'r'
    records = []
    with opener(path, mode) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
