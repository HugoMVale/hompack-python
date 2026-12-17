"""Public result types, common to all solution methods."""

import enum
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


class Status(enum.StrEnum):
    """Outcome of a homotopy solve.

    Attributes
    ----------
    SUCCESS
        The curve was tracked up to `lambda = 1`.
    STOPPED
        The `callback` raised `StopIteration`.
    STEP_LIMIT
        Reached `max_steps` without reaching `lambda = 1`.
    TOLERANCE_TOO_SMALL
        Requested tolerances could not be met, even after increasing them.
    RANK_DEFICIENT_JACOBIAN
        The homotopy map Jacobian lost full rank.
    LOST_CURVE
        The zero curve was lost; retry with smaller tolerances.
    CORRECTOR_FAILED
        The corrector iteration did not converge; tolerances may be too small.
    NONFINITE
        A function or Jacobian produced NaN or Inf that could not be avoided.
    INACCURATE
        The point at `lambda = 1` could not be located accurately.
    LINEAR_SOLVER_FAILED
        A sparse linear system could not be solved. If `linear_solver="iterative"` was
        used, try `"direct"`.
    """

    SUCCESS = "success"
    STOPPED = "stopped"
    STEP_LIMIT = "step_limit"
    TOLERANCE_TOO_SMALL = "tolerance_too_small"
    RANK_DEFICIENT_JACOBIAN = "rank_deficient_jacobian"
    LOST_CURVE = "lost_curve"
    CORRECTOR_FAILED = "corrector_failed"
    NONFINITE = "nonfinite"
    INACCURATE = "inaccurate"
    LINEAR_SOLVER_FAILED = "linear_solver_failed"


STATUS_MESSAGES: dict[Status, str] = {
    Status.SUCCESS: "The solve completed successfully.",
    Status.STOPPED: "The solve was stopped by the callback.",
    Status.STEP_LIMIT: "The step limit was reached; consider increasing `max_steps`.",
    Status.TOLERANCE_TOO_SMALL: "The tolerances are too small; increase `rtol`/`atol`.",
    Status.RANK_DEFICIENT_JACOBIAN: "The Jacobian of the homotopy map lost full rank.",
    Status.LOST_CURVE: "The zero curve was lost; retry with smaller tolerances.",
    Status.CORRECTOR_FAILED: (
        "The corrector iteration did not converge; `rtol`/`atol` may be too small."
    ),
    Status.NONFINITE: "A function or Jacobian returned NaN or Inf.",
    Status.INACCURATE: "The point at `lambda = 1` could not be located accurately.",
    Status.LINEAR_SOLVER_FAILED: (
        "A sparse linear system could not be solved; if `linear_solver` is 'iterative', "
        "try 'direct'."
    ),
}


@dataclass(frozen=True, eq=False)
class Result:
    """Result of a solve.

    Attributes
    ----------
    x : NDArray[np.float64]
        Solution if `success` is true, otherwise the last point reached.
    status : Status
        Outcome of the solve.
    lambda_ : float
        Value of the homotopy parameter at `x`; 1 (within tolerance) on success.
    arc_length : float
        Arc length of the tracked zero curve.
    steps : int
        Number of steps taken along the curve.
    nfev : int
        Number of calls of `f` or `rho`, including those for finite differences.
    njev : int
        Number of calls of `jac`; zero if the Jacobian is approximated.
    rtol : float
        Relative tolerance in effect at the end of the solve.
    atol : float
        Absolute tolerance in effect at the end of the solve.
    method : str
        Solution method.
    """

    x: NDArray[np.float64]
    status: Status
    lambda_: float
    arc_length: float
    steps: int
    nfev: int
    njev: int
    rtol: float
    atol: float
    method: str

    @property
    def success(self) -> bool:
        """Whether a solution was found."""
        return self.status is Status.SUCCESS

    @property
    def message(self) -> str:
        """Description of `status`."""
        return STATUS_MESSAGES[self.status]


@dataclass(frozen=True, eq=False)
class Step:
    """Point of the zero curve, passed to the `callback` after every step.

    Attributes
    ----------
    x : NDArray[np.float64]
        Current value of `x`. It is a copy that can be kept.
    lambda_ : float
        Current value of the homotopy parameter. It can exceed 1 on the last step.
    arc_length : float
        Arc length followed so far. With the `"ode"` method, it can decrease when the
        solver goes back from a step that passed `lambda = 1`.
    step : int
        Number of steps taken so far, starting at 1.
    nfev : int
        Number of calls of `f` or `rho` so far, including those for finite differences.
    njev : int
        Number of calls of `jac` so far.
    """

    x: NDArray[np.float64]
    lambda_: float
    arc_length: float
    step: int
    nfev: int
    njev: int


class HompackError(RuntimeError):
    """Unexpected failure of the HOMPACK library."""


class ToleranceWarning(UserWarning):
    """The solver had to increase the requested tolerances."""


class IgnoredOptionWarning(UserWarning):
    """An argument has no effect, or only a partial one, with the chosen method."""
