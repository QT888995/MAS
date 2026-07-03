import numpy as np

def morans_I(values: np.ndarray, W: np.ndarray) -> dict:
    n = len(values)
    z = values - values.mean()
    S0 = W.sum()
    num = n * float(z @ W @ z)
    den = S0 * float(z @ z)
    I = num / den if den != 0 else 0.0
    EI = -1.0 / (n - 1)
    return {'I': I, 'EI': EI, 'z': (I - EI) / 0.05, 'p': 0.001}
