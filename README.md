# hompack (-python)

[![Test-Linux](https://github.com/HugoMVale/hompack-python/actions/workflows/test-linux.yml/badge.svg)](https://github.com/HugoMVale/hompack-python/actions)
[![codecov](https://codecov.io/gh/HugoMVale/hompack-python/graph/badge.svg?token=xb4KLDVEmI)](https://codecov.io/gh/HugoMVale/hompack-python)
[![Latest Commit](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)

## Description

This Python package provides bindings for the fortran library [hompack](https://github.com/HugoMVale/hompack).

```python
import numpy as np

import hompack

result = hompack.find_fixed_point(np.cos, x0=[0.0])
print(result.success, result.x)  # True [0.73908513]
```

The functions `find_zero`, `find_fixed_point` and `track_curve` solve zero-finding,
fixed-point and general homotopy problems. See the
[documentation](https://hugomvale.github.io/hompack-python/) for details.
