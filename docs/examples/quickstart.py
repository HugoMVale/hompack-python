import numpy as np

import hompack


def f(x):
    """Brown's almost-linear function."""
    v = x + x.sum() - (x.size + 1)
    v[0] = np.prod(x) - 1.0
    return v


result = hompack.find_zero(f, x0=np.zeros(5), rtol=1e-12, atol=1e-12)

if result.success:
    print(result.x)
else:
    print(result.message)
