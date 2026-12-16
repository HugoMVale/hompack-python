"""Generic driver of the solvers of the C API, which share a common set of functions."""

import ctypes
import functools
from collections.abc import Callable
from dataclasses import dataclass, fields
from types import SimpleNamespace
from typing import Any

import numpy as np

from hompack._callbacks import (
    F_FN,
    FJAC_FN,
    MONITOR_FN,
    RHO_FN,
    RHOA_FN,
    RHOJAC_FN,
    Bridge,
)
from hompack._native import load_library
from hompack._problem import Outcome, Problem, ProblemKind
from hompack._result import HompackError, Status

# Values of `hompack_status_code`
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
    13: Status.INACCURATE,
}

# The `ode` method doubles an unachievable tolerance at each restart
_MAX_RESTARTS = 100


class ResultStruct(ctypes.Structure):
    """Mirror of `hompack_result`."""

    _fields_ = [
        ("arc_length", ctypes.c_double),
        ("lambda_", ctypes.c_double),
        ("nfev", ctypes.c_int),
        ("njev", ctypes.c_int),
        ("steps", ctypes.c_int),
        ("rtol_min", ctypes.c_double),
        ("atol_min", ctypes.c_double),
    ]


def config_structure(name: str, doubles: str, ints: str = "max_steps") -> type:
    """Create the mirror of a `hompack_*_config` struct.

    The field names are those of the C struct, listed in the order of its declaration.
    """
    members = [(field, ctypes.c_double) for field in doubles.split()]
    members += [(field, ctypes.c_int) for field in ints.split()]
    return type(name, (ctypes.Structure,), {"_fields_": members})


@dataclass(frozen=True)
class Solver:
    """Description of the `hompack_<prefix>_*` functions of one solution method.

    Parameters
    ----------
    prefix
        Prefix of the functions, e.g. `nf`.
    config_type
        Mirror of `hompack_<prefix>_config`.
    configure
        Function that fills the config with the settings of the problem and the options,
        whose fields have the names of the config.
    tolerances
        Function that returns the `(rtol, atol)` requested in the config.
    has_rhoa
        Whether `hompack_<prefix>_init_rho` takes a callback that updates the parameters.
    """

    prefix: str
    config_type: type
    configure: Callable[[Any, Problem], None]
    tolerances: Callable[[Any], tuple[float, float]]
    has_rhoa: bool = False

    def function(self, name: str):
        """Return the function `hompack_<prefix>_<name>`, with its prototype declared."""
        return getattr(_declare(self), name)


@functools.cache
def _declare(solver: Solver) -> SimpleNamespace:
    """Declare the prototypes of the functions of a solver."""
    library = load_library()
    handle = ctypes.c_void_p
    double_p = ctypes.POINTER(ctypes.c_double)
    config_p = ctypes.POINTER(solver.config_type)
    result_p = ctypes.POINTER(ResultStruct)
    c_int = ctypes.c_int

    init_rho = [handle, c_int, c_int, RHO_FN, RHOJAC_FN]
    if solver.has_rhoa:
        init_rho.append(RHOA_FN)
    init_rho += [MONITOR_FN, handle, config_p]

    prototypes = {
        "create": (handle, []),
        "destroy": (None, [handle]),
        "config_defaults": (None, [config_p]),
        "init_f": (
            c_int,
            [handle, c_int, c_int, F_FN, FJAC_FN, MONITOR_FN, handle, config_p],
        ),
        "init_rho": (c_int, init_rho),
        "solve": (c_int, [handle, double_p, double_p, double_p, result_p]),
        "restart": (c_int, [handle, double_p, result_p]),
        "message": (ctypes.c_char_p, [handle]),
    }
    functions = SimpleNamespace()
    for name, (restype, argtypes) in prototypes.items():
        function = getattr(library, f"hompack_{solver.prefix}_{name}")
        function.restype = restype
        function.argtypes = argtypes
        setattr(functions, name, function)
    return functions


def _error(solver: Solver, handle: int, code: int) -> Exception:
    """Build the exception for a status code that is not a numerical outcome."""
    message = solver.function("message")(handle).decode(errors="replace")
    if code == _INPUT_ERROR:
        return ValueError(message)
    if code == _MEMORY_ERROR:
        return MemoryError(message)
    return HompackError(message)


def configure_rtol_atol(config, problem: Problem) -> None:
    """Set the common settings of the solvers with `answer_rtol` and `answer_atol`."""
    if problem.rtol is not None:
        config.answer_rtol = problem.rtol
    if problem.atol is not None:
        config.answer_atol = problem.atol
    if problem.max_steps is not None:
        config.max_steps = problem.max_steps


def make_config(solver: Solver, problem: Problem, options: Any):
    """Create the config of a solve: defaults, then options, then common settings."""
    config = solver.config_type()
    solver.function("config_defaults")(config)
    for field in fields(options):
        value = getattr(options, field.name)
        if value is not None:
            setattr(config, field.name, value)
    solver.configure(config, problem)
    return config


def run(solver: Solver, problem: Problem, options: Any) -> Outcome:
    """Solve a problem with the given solver.

    Parameters
    ----------
    solver : Solver
        Functions of the solution method.
    problem : Problem
        Problem and common settings.
    options : Any
        Method-specific settings, an instance of the options type of the method.

    Returns
    -------
    Outcome
        Outcome of the solve.
    """
    config = make_config(solver, problem, options)
    rtol, atol = solver.tolerances(config)
    bridge = Bridge()
    n = problem.x0.size
    x = np.full(n, np.nan)
    result = ResultStruct()
    double_p = ctypes.POINTER(ctypes.c_double)
    x_p = x.ctypes.data_as(double_p)

    handle = solver.function("create")()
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
            args = [handle, n, problem.a.size, function, jac]
            if solver.has_rhoa:
                rhoa = bridge.rhoa(problem.update_a)
                args.append(rhoa)
            code = solver.function("init_rho")(*args, monitor, None, config)
        else:
            function = bridge.f(problem.function)
            jac = bridge.fjac(problem.jac)
            a_p = None
            code = solver.function("init_f")(
                handle, problem.kind, n, function, jac, monitor, None, config
            )
        if code != _SUCCESS:
            raise _error(solver, handle, code)

        with bridge.deferred_interrupts():
            code = solver.function("solve")(
                handle, problem.x0.ctypes.data_as(double_p), a_p, x_p, result
            )
            bridge.raise_pending()
            # The library has increased the tolerances and can continue from where it is
            for _ in range(_MAX_RESTARTS):
                if code != _TOL_INCREASED:
                    break
                code = solver.function("restart")(handle, x_p, result)
                bridge.raise_pending()

        if code not in _STATUS:
            raise _error(solver, handle, code)
    finally:
        solver.function("destroy")(handle)

    effective_rtol = max(rtol, result.rtol_min)
    effective_atol = max(atol, result.atol_min)
    return Outcome(
        x=x,
        status=_STATUS[code],
        lambda_=result.lambda_,
        arc_length=result.arc_length,
        steps=result.steps,
        nfev=result.nfev,
        njev=result.njev,
        rtol=effective_rtol,
        atol=effective_atol,
        tolerances_raised=effective_rtol > rtol or effective_atol > atol,
    )
