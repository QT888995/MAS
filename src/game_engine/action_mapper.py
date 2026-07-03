ACTION_TO_IDX = {'compete': 0, 'cooperate': 1, 'negotiate': 2, 'concede': 3, 'escalate': 4}
IDX_TO_ACTION = {v: k for k, v in ACTION_TO_IDX.items()}

COOPERATIVE_ACTIONS = {'cooperate', 'negotiate', 'concede'}
COMPETITIVE_ACTIONS = {'compete', 'escalate'}

def is_cooperative(action: str) -> bool:
    return action in COOPERATIVE_ACTIONS

def action_vector(action: str) -> list:
    v = [0] * 5
    v[ACTION_TO_IDX[action]] = 1
    return v
