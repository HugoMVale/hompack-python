"""Test problems shared by the test modules."""

import numpy as np


def brown_f(x):
    """Brown's almost-linear function, with a zero at `x = 1`."""
    v = x + x.sum() - (x.size + 1)
    v[0] = np.prod(x) - 1.0
    return v


def brown_jac(x):
    """Jacobian of `brown_f`."""
    n = x.size
    jac = np.ones((n, n)) + np.eye(n)
    jac[0, :] = [np.prod(np.delete(x, j)) for j in range(n)]
    return jac


def rho(a, lambda_, x):
    """Linear homotopy with solution `x = a[0] + lambda_*a[1]`."""
    return x - (a[0] + lambda_ * a[1])


def rho_jac(a, lambda_, x):
    """Jacobian of `rho` with respect to `(lambda_, x)`."""
    jac = np.zeros((x.size, x.size + 1))
    jac[:, 0] = -a[1]
    jac[:, 1:] = np.eye(x.size)
    return jac
