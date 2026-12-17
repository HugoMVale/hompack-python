"""Public solution functions."""

import math
import operator
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hompack import _normal_flow, _ode, _quasi_newton
from hompack._normal_flow import NormalFlowOptions
from hompack._ode import OdeOptions
from hompack._problem import LinearSolverKind, Outcome, Problem, ProblemKind
from hompack._quasi_newton import QuasiNewtonOptions
from hompack._result import IgnoredOptionWarning, Result, Step, ToleranceWarning
from hompack._sparse import SparseMatrix, Sparsity

type Method = Literal["normal-flow", "ode", "quasi-newton"]
"""Name of a solution method."""

type LinearSolver = Literal["direct", "iterative"]
"""Name of a solver of sparse linear systems."""

type Options = NormalFlowOptions | OdeOptions | QuasiNewtonOptions
"""Settings specific to a solution method."""

_INT_MAX = 2**31 - 1

_LINEAR_SOLVERS: dict[str, LinearSolverKind] = {
    "direct": LinearSolverKind.DIRECT,
    "iterative": LinearSolverKind.ITERATIVE,
}


@dataclass(frozen=True)
class _MethodEntry:
    solve: Callable[[Problem, Any], Outcome]
    options_type: type
    single_tolerance: bool = False
    update_a: bool = False


# A new method is added by writing its module and registering it here and in `Method`
_METHODS: dict[str, _MethodEntry] = {
    "normal-flow": _MethodEntry(_normal_flow.solve, NormalFlowOptions),
    "ode": _MethodEntry(_ode.solve, OdeOptions, single_tolerance=True, update_a=True),
    "quasi-newton": _MethodEntry(_quasi_newton.solve, QuasiNewtonOptions),
}


def _vector(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value)
    if not np.can_cast(array.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"`{name}` must be real, but got {array.dtype}.")
    vector = np.array(array, dtype=np.float64, ndmin=1, order="C")
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"`{name}` must be a non-empty 1-D array.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"All elements of `{name}` must be finite.")
    return vector


def _solve(
    kind: ProblemKind,
    function: Callable,
    x0: ArrayLike,
    a: ArrayLike | None,
    *,
    jac: Callable | None,
    jac_sparsity: SparseMatrix | None,
    linear_solver: LinearSolver,
    method: Method,
    rtol: float | None,
    atol: float | None,
    max_steps: int | None,
    callback: Callable[[Step], object] | None,
    options: Options | None,
    update_a: Callable | None = None,
) -> Result:
    try:
        entry = _METHODS[method]
    except KeyError:
        names = ", ".join(map(repr, _METHODS))
        raise ValueError(
            f"Unknown method {method!r}; expected one of: {names}."
        ) from None
    if options is not None and not isinstance(options, entry.options_type):
        raise TypeError(
            f"Method {method!r} requires `options` of type "
            f"{entry.options_type.__name__}, not {type(options).__name__}."
        )

    if linear_solver not in _LINEAR_SOLVERS:
        names = ", ".join(map(repr, _LINEAR_SOLVERS))
        raise ValueError(
            f"Unknown linear solver {linear_solver!r}; expected one of: {names}."
        )
    if linear_solver != "direct" and jac_sparsity is None:
        raise ValueError(f"Linear solver {linear_solver!r} requires `jac_sparsity`.")

    if update_a is not None:
        if not callable(update_a):
            raise TypeError("`update_a` must be callable or None.")
        if not entry.update_a:
            raise ValueError(
                f"`update_a` is not supported by method {method!r}; use method 'ode'."
            )

    name = "rho" if kind is ProblemKind.CURVE else "f"
    if not callable(function):
        raise TypeError(f"`{name}` must be callable.")
    for argument, value in (("jac", jac), ("callback", callback)):
        if value is not None and not callable(value):
            raise TypeError(f"`{argument}` must be callable or None.")
    if rtol is not None and not (math.isfinite(rtol) and rtol > 0):
        raise ValueError("`rtol` must be finite and positive.")
    if atol is not None and not (math.isfinite(atol) and atol >= 0):
        raise ValueError("`atol` must be finite and nonnegative.")
    if max_steps is not None:
        max_steps = operator.index(max_steps)
        if not 1 <= max_steps <= _INT_MAX:
            raise ValueError(f"`max_steps` must be between 1 and {_INT_MAX}.")
    if (
        entry.single_tolerance
        and rtol is not None
        and atol is not None
        and rtol != atol
        and atol > 0
    ):
        warnings.warn(
            f"Method {method!r} has a single tolerance, which applies to the relative "
            f"and absolute errors alike; the stricter of `rtol` and `atol` is used.",
            IgnoredOptionWarning,
            stacklevel=3,
        )

    if kind is ProblemKind.CURVE and method == "ode" and update_a is None:
        warnings.warn(
            "Without `update_a`, the integration error of method 'ode' is not removed, "
            "so the solution may not satisfy `rtol` and `atol`; they only bound the "
            "local tracking error.",
            ToleranceWarning,
            stacklevel=3,
        )

    x0 = _vector(x0, "x0")
    sparsity = None
    if jac_sparsity is not None:
        sparsity = Sparsity.from_matrix(jac_sparsity, x0.size)
    problem = Problem(
        kind=kind,
        function=function,
        jac=jac,
        sparsity=sparsity,
        linear_solver=_LINEAR_SOLVERS[linear_solver],
        x0=x0,
        a=None if a is None else _vector(a, "a"),
        update_a=update_a,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        callback=callback,
    )
    outcome = entry.solve(problem, options)
    values = vars(outcome).copy()
    if values.pop("tolerances_raised"):
        warnings.warn(
            "The requested tolerances could not be achieved and were increased to "
            f"rtol={outcome.rtol:.3g}, atol={outcome.atol:.3g}.",
            ToleranceWarning,
            stacklevel=3,
        )
    return Result(method=method, **values)


def find_zero(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    x0: ArrayLike,
    *,
    jac: Callable[[NDArray[np.float64]], ArrayLike | SparseMatrix] | None = None,
    jac_sparsity: SparseMatrix | None = None,
    linear_solver: LinearSolver = "direct",
    method: Method = "quasi-newton",
    rtol: float | None = None,
    atol: float | None = None,
    max_steps: int | None = None,
    callback: Callable[[Step], object] | None = None,
    options: Options | None = None,
) -> Result:
    r"""Find a zero of a nonlinear system, \(f(x) = 0\).

    The zero curve of the homotopy
    \(\rho(\lambda, x) = \lambda f(x) + (1 - \lambda)(x - x_0)\) is tracked from
    \((0, x_0)\) to \(\lambda = 1\). Convergence is guaranteed (for almost all `x0` in
    the ball) if \(f\) is \(C^2\) and \(x \cdot f(x) \ge 0\) on a sphere of some radius.
    The sign of `f` therefore matters: if a solve fails, it can be worth trying `-f`.

    Parameters
    ----------
    f : Callable[[NDArray[np.float64]], ArrayLike]
        Function `f(x)`, returning an array of shape `(n,)`.
    x0 : ArrayLike
        Starting point, of shape `(n,)`.
    jac : Callable[[NDArray[np.float64]], ArrayLike | SparseMatrix] | None
        Jacobian `jac(x)`, returning an array of shape `(n, n)` with `jac[i, j]` the
        derivative of `f[i]` with respect to `x[j]`. If None, it is approximated by
        forward finite differences. With `jac_sparsity`, it must return a sparse matrix.
    jac_sparsity : SparseMatrix | None
        Sparsity pattern of the Jacobian, for large problems: a SciPy sparse array or
        matrix of shape `(n, n)`, in any format, that stores an element wherever the
        Jacobian can be nonzero. Only the positions of the stored elements matter, not
        their values. If `jac` is None, the pattern is used to approximate the Jacobian
        with few evaluations of `f`, usually about as many as there are nonzeros in the
        fullest rows. If None (default), the Jacobian is dense.
    linear_solver : LinearSolver
        Solver of the linear systems if `jac_sparsity` is given: `"direct"` (default; LU
        factorization, robust) or `"iterative"` (GMRES with an incomplete factorization as
        preconditioner). The iterative solver is for large problems whose factors take too
        much memory or time, such as those in three dimensions; it can fail, with the
        status `LINEAR_SOLVER_FAILED`, and may not detect a rank-deficient Jacobian.
    method : Method
        Curve tracking method: `"quasi-newton"` (default; updates a factorization of the
        Jacobian instead of evaluating it anew, which suits expensive Jacobians; this does
        not apply with `jac_sparsity`), `"normal-flow"` or `"ode"` (integration of the
        differential equation of the curve; it has a single tolerance, so the stricter of
        `rtol` and `atol` is used).
    rtol : float | None
        Relative tolerance of the solution. Default: 1e-10.
    atol : float | None
        Absolute tolerance of the solution. Default: 1e-10.
    max_steps : int | None
        Maximum number of steps along the curve. Default: 1000.
    callback : Callable[[Step], object] | None
        Called as `callback(step)` with a `Step` after every step along the curve. It can
        raise `StopIteration` to stop the solve.
    options : Options | None
        Settings specific to `method`: an instance of `NormalFlowOptions`, `OdeOptions` or
        `QuasiNewtonOptions`.

    Returns
    -------
    Result
        Solution and information about the solve. Numerical failures are reported in
        `Result.status`, not raised.

    Raises
    ------
    ValueError
        If an argument is invalid, or a function returns an array of the wrong shape.
    TypeError
        If an argument or a returned value has the wrong type.
    HompackError
        If the library fails unexpectedly.

    Warns
    -----
    ToleranceWarning
        If `rtol` or `atol` had to be increased.

    Notes
    -----
    Exceptions raised by `f`, `jac` or `callback` stop the solve and are propagated.

    Examples
    --------
    >>> import numpy as np
    >>> import hompack
    >>> result = hompack.find_zero(lambda x: x**3 - 8.0, x0=[0.0])
    >>> result.success
    True
    >>> np.round(result.x, 6)
    array([2.])

    A large problem with a tridiagonal Jacobian,
    \(x_i^3 + 2 x_i - x_{i-1} - x_{i+1} = 1\):

    >>> from scipy import sparse
    >>> n = 1000
    >>> A = sparse.diags_array([-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(n, n))
    >>> result = hompack.find_zero(
    ...     lambda x: x**3 + A @ x - 1.0,
    ...     x0=np.zeros(n),
    ...     jac=lambda x: A + sparse.diags_array(3 * x**2),
    ...     jac_sparsity=A,
    ... )
    >>> np.round(result.x[[0, n // 2]], 6)
    array([0.756937, 1.      ])
    """
    return _solve(
        ProblemKind.ZERO,
        f,
        x0,
        None,
        jac=jac,
        jac_sparsity=jac_sparsity,
        linear_solver=linear_solver,
        method=method,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        callback=callback,
        options=options,
    )


def find_fixed_point(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    x0: ArrayLike,
    *,
    jac: Callable[[NDArray[np.float64]], ArrayLike | SparseMatrix] | None = None,
    jac_sparsity: SparseMatrix | None = None,
    linear_solver: LinearSolver = "direct",
    method: Method = "quasi-newton",
    rtol: float | None = None,
    atol: float | None = None,
    max_steps: int | None = None,
    callback: Callable[[Step], object] | None = None,
    options: Options | None = None,
) -> Result:
    r"""Find a fixed point of a nonlinear map, \(f(x) = x\).

    The zero curve of the homotopy
    \(\rho(\lambda, x) = \lambda (x - f(x)) + (1 - \lambda)(x - x_0)\) is tracked from
    \((0, x_0)\) to \(\lambda = 1\). Convergence is guaranteed (for almost all `x0` in
    the ball) if \(f\) is a \(C^2\) map of a ball into itself.

    Parameters
    ----------
    f : Callable[[NDArray[np.float64]], ArrayLike]
        Map `f(x)`, returning an array of shape `(n,)`.
    x0 : ArrayLike
        Starting point, of shape `(n,)`.
    jac : Callable[[NDArray[np.float64]], ArrayLike | SparseMatrix] | None
        Jacobian `jac(x)` of `f`, returning an array of shape `(n, n)`. If None, it is
        approximated by forward finite differences. With `jac_sparsity`, it must return a
        sparse matrix.
    jac_sparsity : SparseMatrix | None
        Sparsity pattern of the Jacobian of `f`, a SciPy sparse array or matrix of shape
        `(n, n)`; see `find_zero`. If None (default), the Jacobian is dense.
    linear_solver : LinearSolver
        Solver of the sparse linear systems, `"direct"` (default) or `"iterative"`; see
        `find_zero`.
    method : Method
        Curve tracking method: `"quasi-newton"` (default; updates a factorization of the
        Jacobian instead of evaluating it anew, which suits expensive Jacobians; this does
        not apply with `jac_sparsity`), `"normal-flow"` or `"ode"` (integration of the
        differential equation of the curve; it has a single tolerance, so the stricter of
        `rtol` and `atol` is used).
    rtol : float | None
        Relative tolerance of the solution. Default: 1e-10.
    atol : float | None
        Absolute tolerance of the solution. Default: 1e-10.
    max_steps : int | None
        Maximum number of steps along the curve. Default: 1000.
    callback : Callable[[Step], object] | None
        Called as `callback(step)` with a `Step` after every step along the curve. It can
        raise `StopIteration` to stop the solve.
    options : Options | None
        Settings specific to `method`: an instance of `NormalFlowOptions`, `OdeOptions` or
        `QuasiNewtonOptions`.

    Returns
    -------
    Result
        Solution and information about the solve.

    See Also
    --------
    find_zero : Description of the exceptions and warnings.

    Examples
    --------
    >>> import numpy as np
    >>> import hompack
    >>> result = hompack.find_fixed_point(np.cos, x0=[0.0])
    >>> np.round(result.x, 6)
    array([0.739085])
    """
    return _solve(
        ProblemKind.FIXED_POINT,
        f,
        x0,
        None,
        jac=jac,
        jac_sparsity=jac_sparsity,
        linear_solver=linear_solver,
        method=method,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        callback=callback,
        options=options,
    )


def track_curve(
    rho: Callable[[NDArray[np.float64], float, NDArray[np.float64]], ArrayLike],
    x0: ArrayLike,
    a: ArrayLike,
    *,
    jac: (
        Callable[
            [NDArray[np.float64], float, NDArray[np.float64]],
            tuple[ArrayLike, ArrayLike | SparseMatrix],
        ]
        | None
    ) = None,
    jac_sparsity: SparseMatrix | None = None,
    linear_solver: LinearSolver = "direct",
    method: Method = "quasi-newton",
    rtol: float | None = None,
    atol: float | None = None,
    max_steps: int | None = None,
    callback: Callable[[Step], object] | None = None,
    options: Options | None = None,
    update_a: Callable[[NDArray[np.float64], float, NDArray[np.float64]], ArrayLike]
    | None = None,
) -> Result:
    r"""Track the zero curve of a homotopy map, \(\rho(a, \lambda, x) = 0\).

    The curve is followed from \((0, x_0)\) to \(\lambda = 1\). The map must be \(C^2\),
    with a Jacobian of full rank along the curve, and \(\partial\rho/\partial x\) must be
    nonsingular at \((0, x_0)\).

    Parameters
    ----------
    rho : Callable[[NDArray[np.float64], float, NDArray[np.float64]], ArrayLike]
        Homotopy map `rho(a, lambda_, x)`, returning an array of shape `(n,)`.
    x0 : ArrayLike
        Solution at `lambda_ = 0`, of shape `(n,)`.
    a : ArrayLike
        Parameter vector of the homotopy map, passed on to `rho` and `jac`.
    jac : Callable | None
        Jacobian `jac(a, lambda_, x)` of `rho`, returning a tuple
        `(drho_dlambda, drho_dx)` with the derivatives with respect to `lambda_`, an array
        of shape `(n,)`, and to `x`, an array of shape `(n, n)`. If None, it is
        approximated by forward finite differences. With `jac_sparsity`, `drho_dx` must be
        a sparse matrix.
    jac_sparsity : SparseMatrix | None
        Sparsity pattern of the Jacobian of `rho` with respect to `x` only, a SciPy sparse
        array or matrix of shape `(n, n)`; see `find_zero`. If None (default), the
        Jacobian is dense.
    linear_solver : LinearSolver
        Solver of the sparse linear systems, `"direct"` (default) or `"iterative"`; see
        `find_zero`.
    method : Method
        Curve tracking method: `"quasi-newton"` (default; updates a factorization of the
        Jacobian instead of evaluating it anew, which suits expensive Jacobians; this does
        not apply with `jac_sparsity`), `"normal-flow"` or `"ode"` (integration of the
        differential equation of the curve; it has a single tolerance, so the stricter of
        `rtol` and `atol` is used).
    rtol : float | None
        Relative tolerance of the solution. Default: 1e-10.
    atol : float | None
        Absolute tolerance of the solution. Default: 1e-10.
    max_steps : int | None
        Maximum number of steps along the curve. Default: 1000.
    callback : Callable[[Step], object] | None
        Called as `callback(step)` with a `Step` after every step along the curve. It can
        raise `StopIteration` to stop the solve.
    options : Options | None
        Settings specific to `method`: an instance of `NormalFlowOptions`, `OdeOptions` or
        `QuasiNewtonOptions`.
    update_a : Callable | None
        Only for `method="ode"`. Function `update_a(a, lambda_, x)`, with the signature of
        `rho`, that returns the value of the parameter vector `a`, of shape `(dima,)`,
        such that the zero curve passes through `(lambda_, x)`. It is used when the
        integrator restarts the curve, to remove the integration error made until then,
        and is recommended whenever such a function can be written. It requires that the
        solutions of \(\rho(a, 1, x) = 0\) do not depend on `a`. Without it, `a` stays
        fixed, the integration error is not removed, the requested tolerances are not
        guaranteed, and a `ToleranceWarning` is issued.

    Returns
    -------
    Result
        Solution and information about the solve.

    See Also
    --------
    find_zero : Description of the exceptions and warnings.

    Examples
    --------
    >>> import numpy as np
    >>> import hompack
    >>> def rho(a, lambda_, x):
    ...     return x - (a[0] + lambda_ * a[1])
    >>> result = hompack.track_curve(rho, x0=[1.0], a=[1.0, 2.0])
    >>> np.round(result.x, 6)
    array([3.])
    """
    if a is None:
        raise TypeError("`a` must be an array, not None.")
    return _solve(
        ProblemKind.CURVE,
        rho,
        x0,
        a,
        jac=jac,
        jac_sparsity=jac_sparsity,
        linear_solver=linear_solver,
        method=method,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        callback=callback,
        options=options,
        update_a=update_a,
    )
