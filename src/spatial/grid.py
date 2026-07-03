import numpy as np
from typing import Dict, Tuple, List

CELL_TYPES = ('residential','green','parking','commercial','recreational','circulation')

class SpatialGrid:
    def __init__(self, shape: Tuple[int,int], cell_size: float = 50.0):
        self.shape = shape
        self.cell_size = cell_size
        self.cells = np.zeros(shape, dtype=np.int8)
        self.attributes: Dict[Tuple[int,int], Dict] = {}
        self.resources: Dict[str, Dict] = {}

    def set_cell(self, r, c, ctype: str, attrs=None):
        self.cells[r, c] = CELL_TYPES.index(ctype)
        self.attributes[(r, c)] = attrs or {}

    def add_resource(self, rid: str, loc: Tuple[float,float], rtype: str, value: float):
        self.resources[rid] = {'loc': np.array(loc), 'type': rtype, 'value': value}

    def cell_center(self, r, c) -> np.ndarray:
        return np.array([(c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size])

    def from_layout(self, layout_array: np.ndarray):
        assert layout_array.shape == self.shape
        self.cells = layout_array.copy()
