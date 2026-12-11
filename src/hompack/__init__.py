"""`hompack` is a package for finding zeros or fixed points of nonlinear systems using 
globally convergent probability-one homotopy algorithms.
"""

import importlib.metadata

from hompack._normal_flow import NormalFlowOptions
from hompack._result import HompackError, Result, Status, Step, ToleranceWarning
from hompack._solve import Method, find_fixed_point, find_zero, track_curve

__all__ = [
    "HompackError",
    "Method",
    "NormalFlowOptions",
    "Result",
    "Status",
    "Step",
    "ToleranceWarning",
    "find_fixed_point",
    "find_zero",
    "track_curve",
]

__version__ = importlib.metadata.version("hompack")
"""Version of the installed package."""
