# hompack

`hompack` provides python bindings for [hompack-fortran].

[hompack-fortran]: https://github.com/HugoMVale/hompack

## Installation

`hompack` requires Python >= 3.12. Besides that, it only requires `numpy`.

In order to install the latest stable version from PyPI do:

```bash
pip install hompack
```

Alternatively, the very latest code (no guarantee it will work!) may be installed directly from
the source code repository:

```bash
pip install git+https://github.com/HugoMVale/hompack-python.git
```

## Usage

| Function           | Problem                                      |
| ------------------ | -------------------------------------------- |
| `find_zero`        | $f(x) = 0$                                   |
| `find_fixed_point` | $f(x) = x$                                   |
| `track_curve`      | $\rho(a, \lambda, x) = 0$, up to $\lambda=1$ |

```python
--8 < --"examples/quickstart.py"
```

The Jacobian `jac` is optional; without it, forward finite differences are used.

The solution method is selected with the argument `method`. Currently, only
`"normal-flow"` is available. Settings that are specific to a method are passed with
`options`, for example `options=hompack.NormalFlowOptions(max_step=0.1)`.

### Results and errors

Numerical failures, such as reaching `max_steps`, do not raise: check `result.success`,
`result.status` and `result.message`. Invalid arguments raise `ValueError` or `TypeError`,
and exceptions raised inside `f`, `jac` or `callback` are propagated.

If the requested tolerances cannot be achieved, they are increased, a
`ToleranceWarning` is issued, and the values used are reported in `result.rtol` and
`result.atol`.

### Following the curve

The `callback` is called after every step along the zero curve, and can stop the solve by
raising `StopIteration`.

```python
path = []
result = hompack.find_zero(f, x0, callback=path.append)
```
