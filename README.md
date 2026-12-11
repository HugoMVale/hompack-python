# hompack (-python)

[![Test-Linux](https://github.com/HugoMVale/hompack-python/actions/workflows/test-linux.yml/badge.svg)](https://github.com/HugoMVale/hompack-python/actions)
[![codecov](https://codecov.io/gh/HugoMVale/hompack-python/graph/badge.svg?token=xb4KLDVEmI)](https://codecov.io/gh/HugoMVale/hompack-python)
[![Latest Commit](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)

## Description

This Python package provides bindings for the Fortran library [hompack](https://github.com/HugoMVale/hompack), which finds zeros or fixed points of nonlinear systems using globally convergent probability-one homotopy algorithms.

## Installation

Install the package via `pip`:

```sh
pip install hompack
```

## Documentation and Usage

The following example demonstrates finding a fixed point of a function. For more detailed examples and explanations, see the [documentation](https://hugomvale.github.io/hompack-python/) pages.

```python
import numpy as np

import hompack

result = hompack.find_fixed_point(np.cos, x0=[0.0])
print(result.success, result.x)  # True [0.73908513]
```



# hompack (-python)

[![Test-Linux](https://github.com/HugoMVale/hompack-python/actions/workflows/test-linux.yml/badge.svg)](https://github.com/HugoMVale/hompack-python/actions)
[![codecov](https://codecov.io/gh/HugoMVale/hompack-python/graph/badge.svg?token=xb4KLDVEmI)](https://codecov.io/gh/HugoMVale/hompack-python)
[![Latest Commit](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)](https://img.shields.io/github/last-commit/HugoMVale/hompack-python)

## Description

This Python package provides bindings for the Fortran library [hompack](https://github.com/HugoMVale/hompack), which finds zeros or fixed points of nonlinear systems using globally convergent probability-one homotopy algorithms.

## Installation

Install the package via `pip`:

```sh
pip install hompack