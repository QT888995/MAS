import json, os
from typing import List, Dict

STAKEHOLDER_DEFAULTS = {
    "elderly_resident": {
        "age_range": [60, 85], "preference": "quiet_green", "spatial_sensitivity": "high",
        "initial_emotion": [0.4, 0.3, 0.1, 0.6],
        "traits": ["risk_averse", "routine_oriented", "community_attached"]
    },
    "young_family": {
        "age_range": [28, 42], "preference": "play_area_safety", "spatial_sensitivity": "high",
        "initial_emotion": [0.5, 0.2, 0.1, 0.5],
        "traits": ["protective", "socially_active", "negotiation_willing"]
    },
    "car_commuter": {
        "age_range": [25, 55], "preference": "parking_access", "spatial_sensitivity": "medium",
        "initial_emotion": [0.4, 0.3, 0.2, 0.4],
        "traits": ["time_pressured", "individual_focused"]
    },
    "non_car_resident": {
        "age_range": [20, 70], "preference": "green_walkability", "spatial_sensitivity": "low",
        "initial_emotion": [0.5, 0.2, 0.1, 0.5],
        "traits": ["environment_conscious"]
    },
    "property_manager": {
        "age_range": [30, 55], "preference": "fee_collection_cost", "spatial_sensitivity": "medium",
        "initial_emotion": [0.5, 0.2, 0.1, 0.5],
        "traits": ["pragmatic", "conflict_averse", "budget_conscious"]
    },
    "committee_official": {
        "age_range": [35, 60], "preference": "stability_compliance", "spatial_sensitivity": "low",
        "initial_emotion": [0.5, 0.1, 0.05, 0.6],
        "traits": ["policy_oriented", "mediating"]
    },
    "shop_owner": {
        "age_range": [25, 60], "preference": "customer_access_signage", "spatial_sensitivity": "high",
        "initial_emotion": [0.4, 0.3, 0.2, 0.3],
        "traits": ["profit_driven", "territorial"]
    }
}

def load_personas(path: str) -> List[Dict]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

def generate_population(scenario_cfg: Dict, seed: int = 42) -> List[Dict]:
    import numpy as np
    rng = np.random.RandomState(seed)
    agents = []
    for stype, count in scenario_cfg['population'].items():
        defaults = STAKEHOLDER_DEFAULTS[stype]
        for i in range(count):
            age = rng.randint(defaults['age_range'][0], defaults['age_range'][1])
            agents.append({
                'id': f"{stype}_{i:03d}",
                'type': stype,
                'age': int(age),
                'preference': defaults['preference'],
                'spatial_sensitivity': defaults['spatial_sensitivity'],
                'initial_emotion': defaults['initial_emotion'],
                'traits': defaults['traits'],
                'home_loc': scenario_cfg['home_locations'][stype][i]
            })
    return agents
