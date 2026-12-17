"""Ordinary differential equation method.

It uses the `hompack_df_*` and `hompack_ds_*` functions of the C API.
"""

from dataclasses import dataclass

from hompack import _driver
from hompack._options import validate_options
from hompack._problem import Outcome, Problem

_Config = _driver.config_structure("hompack_df_config", "track_tol answer_tol")


@dataclass(frozen=True, kw_only=True)
class OdeOptions:
    """Tuning parameters specific to the ordinary differential equation method.

    The names are those of the fields of `hompack_df_config`. Every parameter is
    optional; None selects the default of the library. The tolerance of the solution
    (`answer_tol`) and the step limit are set by the arguments `rtol`, `atol` and
    `max_steps` of the solution functions.

    Parameters
    ----------
    track_tol : float, optional
        Local error tolerance of the integrator while tracking the curve. Default:
        `0.5*sqrt(answer_tol)`, or a hundredth of it for curve tracking without
        `update_a`.
    """

    track_tol: float | None = None

    def __post_init__(self) -> None:
        validate_options(self)


def _configure(config, problem: Problem) -> None:
    # `answer_tol` bounds the error relative to `1 + |x|`, so it acts as `rtol` and `atol`
    # alike; to honor both, the stricter one is used (an `atol` of zero imposes nothing)
    given = [tol for tol in (problem.rtol, problem.atol) if tol]
    if given:
        config.answer_tol = min(given)
    if problem.max_steps is not None:
        config.max_steps = problem.max_steps


SOLVER = _driver.Solver(
    dense_prefix="df",
    sparse_prefix="ds",
    config_type=_Config,
    configure=_configure,
    tolerances=lambda config: (config.answer_tol, config.answer_tol),
    has_rhoa=True,
)


def solve(problem: Problem, options: OdeOptions | None) -> Outcome:
    """Solve a problem with the ordinary differential equation method."""
    return _driver.run(SOLVER, problem, options or OdeOptions())
