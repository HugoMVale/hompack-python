"""Quasi-Newton method with augmented Jacobian matrix.

It uses the `hompack_qf_*` and `hompack_qs_*` functions of the C API.
"""

from dataclasses import dataclass

from hompack import _driver
from hompack._options import validate_options
from hompack._problem import Outcome, Problem

_Config = _driver.config_structure(
    "hompack_qf_config",
    "track_rtol track_atol answer_rtol answer_atol hmin hmax bmin bmax",
)


@dataclass(frozen=True, kw_only=True)
class QuasiNewtonOptions:
    """Tuning parameters specific to the quasi-Newton method.

    The names are those of the fields of `hompack_qf_config`. Every parameter is
    optional; None selects the default of the library. The tolerances of the solution
    and the step limit are set by the arguments `rtol`, `atol` and `max_steps` of the
    solution functions.

    Parameters
    ----------
    track_rtol : float, optional
        Relative tolerance of the corrector while tracking the curve. Default:
        `0.5*sqrt(rtol)`.
    track_atol : float, optional
        Absolute tolerance of the corrector while tracking the curve. Default:
        `0.5*sqrt(atol)`.
    hmin : float, optional
        Minimum step size. Default: `(sqrt(n + 1) + 4)*eps`.
    hmax : float, optional
        Maximum step size. Default: `max(1, 0.1*sqrt(n))`.
    bmin : float, optional
        Minimum step-size reduction factor, at most 1. Default: 0.1.
    bmax : float, optional
        Maximum step-size expansion factor, at least 1. Default: 7.
    """

    track_rtol: float | None = None
    track_atol: float | None = None
    hmin: float | None = None
    hmax: float | None = None
    bmin: float | None = None
    bmax: float | None = None

    def __post_init__(self) -> None:
        validate_options(self)


SOLVER = _driver.Solver(
    dense_prefix="qf",
    sparse_prefix="qs",
    config_type=_Config,
    configure=_driver.configure_rtol_atol,
    tolerances=lambda config: (config.answer_rtol, config.answer_atol),
)


def solve(problem: Problem, options: QuasiNewtonOptions | None) -> Outcome:
    """Solve a problem with the quasi-Newton method."""
    return _driver.run(SOLVER, problem, options or QuasiNewtonOptions())
