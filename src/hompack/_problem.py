"""Internal interface between the public functions and the solution methods."""

import enum
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hompack._result import Status, Step
from hompack._sparse import Sparsity


class ProblemKind(enum.IntEnum):
    """Values of `hompack_problem_type`."""

    FIXED_POINT = 0
    ZERO = -1
    CURVE = -2


class LinearSolverKind(enum.IntEnum):
    """Values of `hompack_linear_solver`."""

    DIRECT = 1
    ITERATIVE = 2


@dataclass(frozen=True)
class Problem:
    """Validated problem and the settings common to all methods.

    `function` and `jac` are `f(x)` and its Jacobian, or, for `ProblemKind.CURVE`,
    `rho(a, lambda_, x)` and its Jacobian. `a` and `update_a` are None for the other
    kinds. `sparsity` is the pattern of the Jacobian with respect to `x`, or None if it is
    dense; `linear_solver` only applies to sparse Jacobians.
    """

    kind: ProblemKind
    function: Callable
    jac: Callable | None
    sparsity: Sparsity | None
    linear_solver: LinearSolverKind
    x0: NDArray[np.float64]
    a: NDArray[np.float64] | None
    update_a: Callable | None
    rtol: float | None
    atol: float | None
    max_steps: int | None
    callback: Callable[[Step], object] | None


@dataclass(frozen=True)
class Outcome:
    """What a method reports about a solve."""

    x: NDArray[np.float64]
    status: Status
    lambda_: float
    arc_length: float
    steps: int
    nfev: int
    njev: int
    rtol: float
    atol: float
    tolerances_raised: bool
