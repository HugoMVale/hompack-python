"""`hompack` is a package for finding zeros or fixed points of nonlinear systems using
globally convergent probability-one homotopy algorithms.
"""

import importlib.metadata

from hompack._normal_flow import NormalFlowOptions
from hompack._ode import OdeOptions
from hompack._quasi_newton import QuasiNewtonOptions
from hompack._result import (
    HompackError,
    IgnoredOptionWarning,
    Result,
    Status,
    Step,
    ToleranceWarning,
)
from hompack._solve import (
    LinearSolver,
    Method,
    Options,
    find_fixed_point,
    find_zero,
    track_curve,
)
from hompack._sparse import SparseMatrix

__all__ = [
    "HompackError",
    "IgnoredOptionWarning",
    "LinearSolver",
    "Method",
    "NormalFlowOptions",
    "OdeOptions",
    "Options",
    "QuasiNewtonOptions",
    "Result",
    "SparseMatrix",
    "Status",
    "Step",
    "ToleranceWarning",
    "find_fixed_point",
    "find_zero",
    "track_curve",
]

__version__ = importlib.metadata.version("hompack")
"""Version of the installed package."""
