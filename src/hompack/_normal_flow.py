"""Normal-flow method (`hompack_nf_*` functions of the C API)."""

import ctypes
import functools
import math
import warnings
from dataclasses import dataclass, fields

import numpy as np

from hompack._callbacks import (
    F_FN,
    FJAC_FN,
    MONITOR_FN,
    RHO_FN,
    RHOJAC_FN,
    Bridge,
)
from hompack._native import load_library
from hompack._problem import Outcome, Problem, ProblemKind
from hompack._result import HompackError, Status, ToleranceWarning

# Values of `hompack_nf_status_code`
_SUCCESS = 1
_TOL_INCREASED = 2
_INPUT_ERROR = 7
_MEMORY_ERROR = 8

_STATUS = {
    _SUCCESS: Status.SUCCESS,
    _TOL_INCREASED: Status.TOLERANCE_TOO_SMALL,
    3: Status.STEP_LIMIT,
    4: Status.RANK_DEFICIENT_JACOBIAN,
    5: Status.LOST_CURVE,
    6: Status.CORRECTOR_FAILED,
    11: Status.STOPPED,
    12: Status.NONFINITE,
}

_MAX_RESTARTS = 10


@dataclass(frozen=True, kw_only=True)
class NormalFlowOptions:
    """Tuning parameters specific to the normal-flow method.

    Every parameter is optional; None selects the default of the library.

    Parameters
    ----------
    track_rtol : float, optional
        Relative tolerance of the corrector while tracking the curve. Default:
        `0.5*sqrt(rtol)`.
    track_atol : float, optional
        Absolute tolerance of the corrector while tracking the curve. Default:
        `0.5*sqrt(atol)`.
    curvature_switch : float, optional
        Curvature above which `rtol` and `atol` are also used for tracking. Default: 10.
    ideal_contraction : float, optional
        Ideal contraction factor of the Newton iteration. Default: 0.5.
    ideal_residual : float, optional
        Ideal residual reduction factor of the Newton iteration. Default: 0.01.
    ideal_distance : float, optional
        Ideal distance factor of the Newton iteration. Default: 0.5.
    min_step : float, optional
        Minimum step size. Default: `(sqrt(n + 1) + 4)*eps`.
    max_step : float, optional
        Maximum step size. Default: 1.
    min_step_factor : float, optional
        Minimum step-size reduction factor, at most 1. Default: 0.1.
    max_step_factor : float, optional
        Maximum step-size expansion factor, at least 1. Default: 3.
    step_order : float, optional
        Assumed operating order of the step-size estimate. Default: 2.
    """

    track_rtol: float | None = None
    track_atol: float | None = None
    curvature_switch: float | None = None
    ideal_contraction: float | None = None
    ideal_residual: float | None = None
    ideal_distance: float | None = None
    min_step: float | None = None
    max_step: float | None = None
    min_step_factor: float | None = None
    max_step_factor: float | None = None
    step_order: float | None = None

    def __post_init__(self) -> None:
        """Reject values that the library would reject or silently replace."""
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            zero_allowed = field.name == "curvature_switch"
            if not (math.isfinite(value) and (value > 0 or zero_allowed and value == 0)):
                bound = "nonnegative" if zero_allowed else "positive"
                raise ValueError(f"`{field.name}` must be finite and {bound}.")


# Names of the fields of `hompack_nf_config` that differ from those of the options
_CONFIG_FIELDS = {
    "track_rtol": "arcre",
    "track_atol": "arcae",
    "curvature_switch": "cursw",
    "ideal_contraction": "lideal",
    "ideal_residual": "rideal",
    "ideal_distance": "dideal",
    "min_step": "hmin",
    "max_step": "hmax",
    "min_step_factor": "bmin",
    "max_step_factor": "bmax",
    "step_order": "p",
}


class _Config(ctypes.Structure):
    """Mirror of `hompack_nf_config`."""

    _fields_ = [
        (name, ctypes.c_double)
        for name in (
            "arcre arcae ansre ansae cursw lideal rideal dideal hmin hmax bmin bmax p"
        ).split()
    ] + [("max_steps", ctypes.c_int)]


class _Result(ctypes.Structure):
    """Mirror of `hompack_nf_result`."""

    _fields_ = [
        ("arc_length", ctypes.c_double),
        ("lambda_", ctypes.c_double),
        ("nfe", ctypes.c_int),
        ("steps", ctypes.c_int),
    ]


@functools.cache
def _library() -> ctypes.CDLL:
    """Load the library and declare the prototypes of the normal-flow functions."""
    library = load_library()
    handle = ctypes.c_void_p
    double_p = ctypes.POINTER(ctypes.c_double)
    config_p = ctypes.POINTER(_Config)
    result_p = ctypes.POINTER(_Result)
    c_int = ctypes.c_int

    prototypes = {
        "create": (handle, []),
        "destroy": (None, [handle]),
        "config_defaults": (None, [config_p]),
        "init_f": (
            c_int,
            [handle, c_int, c_int, F_FN, FJAC_FN, MONITOR_FN, handle, config_p],
        ),
        "init_rho": (
            c_int,
            [handle, c_int, c_int, RHO_FN, RHOJAC_FN, MONITOR_FN, handle, config_p],
        ),
        "solve": (c_int, [handle, double_p, double_p, double_p, result_p]),
        "restart": (c_int, [handle, double_p, result_p]),
        "get_config": (c_int, [handle, config_p]),
        "message": (ctypes.c_char_p, [handle]),
    }
    for name, (restype, argtypes) in prototypes.items():
        function = getattr(library, f"hompack_nf_{name}")
        function.restype = restype
        function.argtypes = argtypes
    return library


def _make_config(problem: Problem, options: NormalFlowOptions) -> _Config:
    config = _Config()
    _library().hompack_nf_config_defaults(config)
    for name, config_name in _CONFIG_FIELDS.items():
        value = getattr(options, name)
        if value is not None:
            setattr(config, config_name, value)
    if problem.rtol is not None:
        config.ansre = problem.rtol
    if problem.atol is not None:
        config.ansae = problem.atol
    if problem.max_steps is not None:
        config.max_steps = problem.max_steps
    return config


def _error(handle: int, code: int) -> Exception:
    """Build the exception for a status code that is not a numerical outcome."""
    message = _library().hompack_nf_message(handle).decode(errors="replace")
    if code == _INPUT_ERROR:
        return ValueError(message)
    if code == _MEMORY_ERROR:
        return MemoryError(message)
    return HompackError(message)


def solve(problem: Problem, options: NormalFlowOptions | None) -> Outcome:
    """Solve a problem with the normal-flow method.

    Parameters
    ----------
    problem : Problem
        Problem and common settings.
    options : NormalFlowOptions or None
        Method-specific settings.

    Returns
    -------
    Outcome
        Outcome of the solve.
    """
    library = _library()
    config = _make_config(problem, options or NormalFlowOptions())
    bridge = Bridge()
    n = problem.x0.size
    x = np.full(n, np.nan)
    result = _Result()
    double_p = ctypes.POINTER(ctypes.c_double)
    x_p = x.ctypes.data_as(double_p)

    handle = library.hompack_nf_create()
    if not handle:
        raise MemoryError("Could not create the HOMPACK solver.")
    try:
        # The wrappers must stay referenced until the solver is destroyed
        monitor = bridge.monitor(problem.callback)
        if problem.kind is ProblemKind.CURVE:
            assert problem.a is not None
            function = bridge.rho(problem.function)
            jac = bridge.rhojac(problem.jac)
            a_p = problem.a.ctypes.data_as(double_p)
            code = library.hompack_nf_init_rho(
                handle, n, problem.a.size, function, jac, monitor, None, config
            )
        else:
            function = bridge.f(problem.function)
            jac = bridge.fjac(problem.jac)
            a_p = None
            code = library.hompack_nf_init_f(
                handle, problem.kind, n, function, jac, monitor, None, config
            )
        if code != _SUCCESS:
            raise _error(handle, code)

        with bridge.deferred_interrupts():
            code = library.hompack_nf_solve(
                handle, problem.x0.ctypes.data_as(double_p), a_p, x_p, result
            )
            bridge.raise_pending()
            # The library has increased the tolerances and can continue from where it is
            for _ in range(_MAX_RESTARTS):
                if code != _TOL_INCREASED:
                    break
                code = library.hompack_nf_restart(handle, x_p, result)
                bridge.raise_pending()

        if code not in _STATUS:
            raise _error(handle, code)

        effective = _Config()
        library.hompack_nf_get_config(handle, effective)
    finally:
        library.hompack_nf_destroy(handle)

    if effective.ansre > config.ansre or effective.ansae > config.ansae:
        warnings.warn(
            "The requested tolerances could not be achieved and were increased to "
            f"rtol={effective.ansre:.3g}, atol={effective.ansae:.3g}.",
            ToleranceWarning,
            stacklevel=3,
        )

    return Outcome(
        x=x,
        status=_STATUS[code],
        lambda_=result.lambda_,
        arc_length=result.arc_length,
        steps=result.steps,
        nfev=bridge.nfev,
        njev=bridge.njev,
        rtol=effective.ansre,
        atol=effective.ansae,
    )
