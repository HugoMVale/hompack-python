"""Validation shared by the options of the solution methods."""

import math
from dataclasses import fields
from typing import Any


def validate_options(options: Any, nonnegative: tuple[str, ...] = ()) -> None:
    """Check that the set fields of an options dataclass are finite and positive.

    Parameters
    ----------
    options : Any
        Instance of an options dataclass; None means "default".
    nonnegative : tuple[str, ...]
        Names of the fields that can also be zero.

    Raises
    ------
    ValueError
        If a field is not finite, or is not positive (nonnegative for `nonnegative`).
    """
    for field in fields(options):
        value = getattr(options, field.name)
        if value is None:
            continue
        zero_allowed = field.name in nonnegative
        if not (math.isfinite(value) and (value > 0 or zero_allowed and value == 0)):
            bound = "nonnegative" if zero_allowed else "positive"
            raise ValueError(f"`{field.name}` must be finite and {bound}.")
