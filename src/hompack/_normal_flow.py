"""Normal-flow method (`hompack_nf_*` and `hompack_ns_*` functions of the C API)."""

from dataclasses import dataclass

from hompack import _driver
from hompack._options import validate_options
from hompack._problem import Outcome, Problem

_Config = _driver.config_structure(
    "hompack_nf_config",
    "track_rtol track_atol answer_rtol answer_atol cursw lideal rideal dideal "
    "hmin hmax bmin bmax p",
)


@dataclass(frozen=True, kw_only=True)
class NormalFlowOptions:
    """Tuning parameters specific to the normal-flow method.

    The names are those of the fields of `hompack_nf_config`. Every parameter is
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
    cursw : float, optional
        Curvature above which `rtol` and `atol` are also used for tracking. Default: 10.
    lideal : float, optional
        Ideal contraction factor of the Newton iteration. Default: 0.5.
    rideal : float, optional
        Ideal residual reduction factor of the Newton iteration. Default: 0.01.
    dideal : float, optional
        Ideal distance factor of the Newton iteration. Default: 0.5.
    hmin : float, optional
        Minimum step size. Default: `(sqrt(n + 1) + 4)*eps`.
    hmax : float, optional
        Maximum step size. Default: `max(1, 0.1*sqrt(n))`.
    bmin : float, optional
        Minimum step-size reduction factor, at most 1. Default: 0.1.
    bmax : float, optional
        Maximum step-size expansion factor, at least 1. Default: 3.
    p : float, optional
        Assumed operating order of the step-size estimate. Default: 2.
    """

    track_rtol: float | None = None
    track_atol: float | None = None
    cursw: float | None = None
    lideal: float | None = None
    rideal: float | None = None
    dideal: float | None = None
    hmin: float | None = None
    hmax: float | None = None
    bmin: float | None = None
    bmax: float | None = None
    p: float | None = None

    def __post_init__(self) -> None:
        validate_options(self, nonnegative=("cursw",))


SOLVER = _driver.Solver(
    dense_prefix="nf",
    sparse_prefix="ns",
    config_type=_Config,
    configure=_driver.configure_rtol_atol,
    tolerances=lambda config: (config.answer_rtol, config.answer_atol),
)


def solve(problem: Problem, options: NormalFlowOptions | None) -> Outcome:
    """Solve a problem with the normal-flow method."""
    return _driver.run(SOLVER, problem, options or NormalFlowOptions())
