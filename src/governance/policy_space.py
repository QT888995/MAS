POLICY_DIMENSIONS = {
    'parking_ratio': {'type': 'continuous', 'range': [0.3, 0.8]},
    'green_ratio': {'type': 'continuous', 'range': [0.2, 0.7]},
    'noise_hours': {'type': 'discrete', 'values': ['6-8', '7-9', '7-10', '8-10', '8-11']},
    'compensation': {'type': 'continuous', 'range': [0, 500]},
    'penalty_level': {'type': 'ordinal', 'values': ['none', 'warning', 'fine', 'ban']},
    'timeshare_type': {'type': 'categorical', 'values': ['fixed', 'rotating', 'priority']}
}

class PolicySpace:
    def __init__(self, dims=None):
        self.dims = dims or POLICY_DIMENSIONS

    def continuous_bounds(self):
        return {k: tuple(v['range']) for k, v in self.dims.items() if v['type'] == 'continuous'}

    def sample_random(self, rng):
        import numpy as np
        policy = {}
        for k, v in self.dims.items():
            if v['type'] == 'continuous':
                policy[k] = rng.uniform(*v['range'])
            elif v['type'] in ('discrete', 'ordinal', 'categorical'):
                policy[k] = rng.choice(v['values'])
        return policy
