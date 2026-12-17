# hompack

`hompack` provides python bindings for [hompack-fortran].

[hompack-fortran]: https://github.com/HugoMVale/hompack

## Installation

`hompack` requires Python >= 3.12. Besides that, it only requires `numpy`. Sparse
Jacobians are given as `scipy.sparse` arrays, so `scipy` is needed to use them.

In order to install the latest stable version from PyPI do:

```bash
pip install hompack
```

Alternatively, the very latest code (no guarantee it will work!) may be installed directly from
the source code repository:

```bash
pip install git+https://github.com/HugoMVale/hompack-python.git
```
