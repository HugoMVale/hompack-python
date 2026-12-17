"""Tests of the solution functions with sparse Jacobians."""

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import sparse

import hompack
from hompack import SparseMatrix, Status
from hompack._sparse import Sparsity

N = 30
METHODS = ["normal-flow", "ode", "quasi-newton"]
LINEAR_SOLVERS = ["direct", "iterative"]
EXACT = 1.0 + np.arange(N) / N

# A nonsymmetric tridiagonal matrix
MATRIX = sparse.diags_array([-0.5, 3.0, -2.0], offsets=[-1, 0, 1], shape=(N, N)).tocsr()


@pytest.fixture(params=METHODS)
def method(request):
    """Name of each solution method."""
    return request.param


@pytest.fixture(params=LINEAR_SOLVERS)
def linear_solver(request):
    """Name of each linear solver."""
    return request.param


def f(x):
    """Nonlinear function with a tridiagonal Jacobian and a zero at `EXACT`."""
    return MATRIX @ (x - EXACT) + 0.1 * (x**3 - EXACT**3)


def jac(x):
    """Sparse Jacobian of `f`."""
    return MATRIX + sparse.diags_array(0.3 * x**2)


def rho(a, lambda_, x):
    """Homotopy from `x = a` to the zero of `f`."""
    return lambda_ * f(x) + (1.0 - lambda_) * (x - a)


def rho_jac(a, lambda_, x):
    """Jacobian of `rho`, as a tuple `(drho_dlambda, drho_dx)`."""
    identity = sparse.eye_array(x.size)
    return f(x) - (x - a), lambda_ * jac(x) + (1.0 - lambda_) * identity


@pytest.mark.parametrize("analytic", [False, True])
def test_find_zero(method, linear_solver, analytic):
    """Find the same zero as with a dense Jacobian, with exact call counts."""
    calls = {"f": 0, "jac": 0}

    def count_f(x):
        calls["f"] += 1
        return f(x)

    def count_jac(x):
        calls["jac"] += 1
        return jac(x)

    result = hompack.find_zero(
        count_f,
        np.zeros(N),
        jac=count_jac if analytic else None,
        jac_sparsity=MATRIX,
        linear_solver=linear_solver,
        method=method,
    )
    assert result.success
    assert result.method == method
    assert (result.nfev, result.njev) == (calls["f"], calls["jac"])
    assert (result.njev > 0) is analytic
    np.testing.assert_allclose(result.x, EXACT, rtol=1e-7)


@pytest.mark.parametrize("analytic", [False, True])
def test_find_fixed_point(method, linear_solver, analytic):
    """Find a fixed point with a sparse Jacobian."""
    identity = sparse.eye_array(N)
    result = hompack.find_fixed_point(
        lambda x: x - f(x),
        np.zeros(N),
        jac=(lambda x: identity - jac(x)) if analytic else None,
        jac_sparsity=MATRIX,
        linear_solver=linear_solver,
        method=method,
    )
    assert result.success
    np.testing.assert_allclose(result.x, EXACT, rtol=1e-7)


@pytest.mark.parametrize("analytic", [False, True])
def test_track_curve(method, linear_solver, analytic):
    """Track a curve with a sparse Jacobian."""
    update_a = None
    if method == "ode":

        def update_a(a, lambda_, x):
            return x + lambda_ / (1.0 - lambda_) * f(x)

    result = hompack.track_curve(
        rho,
        np.zeros(N),
        np.zeros(N),
        jac=rho_jac if analytic else None,
        jac_sparsity=MATRIX,
        linear_solver=linear_solver,
        method=method,
        update_a=update_a,
    )
    assert result.success
    np.testing.assert_allclose(result.x, EXACT, rtol=1e-6)


def test_parameters_of_another_size():
    """Distinguish `dima`, `n` and `nnz` in the Jacobian of a curve."""

    def curve(a, lambda_, x):
        return x - (a[0] + lambda_ * a[1])

    def curve_jac(a, lambda_, x):
        assert (a.size, x.size) == (2, 3)
        return np.full(3, -a[1]), sparse.eye_array(3)

    result = hompack.track_curve(
        curve, np.ones(3), [1.0, 2.0], jac=curve_jac, jac_sparsity=sparse.eye_array(3)
    )
    assert result.success
    np.testing.assert_allclose(result.x, 3.0)


def test_finite_differences_use_the_sparsity():
    """Approximate a tridiagonal Jacobian with few evaluations."""
    arguments = {"f": f, "x0": np.zeros(N), "method": "normal-flow"}
    dense = hompack.find_zero(**arguments)
    result = hompack.find_zero(**arguments, jac_sparsity=MATRIX)
    assert result.steps == dense.steps
    assert result.nfev < dense.nfev / 5


@pytest.mark.parametrize("sparse_type", [sparse.csr_array, sparse.csr_matrix])
@pytest.mark.parametrize("form", ["csr", "csc", "coo", "lil", "dok", "dia", "bsr"])
def test_formats(form, sparse_type):
    """Accept all formats, for the pattern and for the Jacobian."""
    result = hompack.find_zero(
        f,
        np.zeros(N),
        jac=lambda x: sparse_type(jac(x)).asformat(form),
        jac_sparsity=sparse_type(MATRIX).asformat(form),
    )
    assert result.success
    np.testing.assert_allclose(result.x, EXACT)


def _values(pattern, matrix):
    """Expand the values that are passed to the library to a dense matrix."""
    sparsity = Sparsity.from_matrix(pattern, pattern.shape[0])
    values = sparsity.values_of(matrix)
    assert values.shape == (sparsity.nnz,)
    return sparse.csr_array(
        (values, sparsity.indices, sparsity.indptr), shape=pattern.shape
    ).toarray()


def test_values_of_random_matrices():
    """Find the values of matrices whose structure differs from the pattern."""
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 40):
        for _ in range(20):
            mask = rng.random((n, n)) < rng.random()
            dense = np.where(mask & (rng.random((n, n)) < 0.7), rng.random((n, n)), 0.0)
            pattern = sparse.csr_array(mask)
            np.testing.assert_array_equal(_values(pattern, pattern * 2.0), 2.0 * mask)
            # A subset of the pattern, in another format
            for form in ("csr", "csc", "coo"):
                matrix = sparse.coo_array(dense).asformat(form)
                np.testing.assert_array_equal(_values(pattern, matrix), dense)


def test_unsorted_and_repeated_elements():
    """Sort the columns and add repeated elements, without changing the arguments."""
    indices = np.array([2, 0, 0, 1, 2])
    indptr = np.array([0, 3, 4, 5])
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    matrix = sparse.csr_array((data, indices, indptr), shape=(3, 3))
    expected = [[5.0, 0.0, 1.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]
    np.testing.assert_array_equal(_values(matrix, matrix), expected)
    np.testing.assert_array_equal(matrix.indices, [2, 0, 0, 1, 2])
    np.testing.assert_array_equal(matrix.data, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_stored_zeros_belong_to_the_pattern():
    """Use the positions of the elements of the pattern, and not their values."""
    pattern = MATRIX.copy()
    pattern.data[:] = 0.0
    result = hompack.find_zero(f, np.zeros(N), jac=jac, jac_sparsity=pattern)
    assert result.success
    np.testing.assert_allclose(result.x, EXACT)


def test_nonzero_outside_the_pattern():
    """Reject a nonzero, but not a stored zero, outside the pattern."""
    pattern = sparse.eye_array(3).tocsr()
    data = np.array([1.0, 0.0, 1.0, 1.0])
    matrix = sparse.csr_array((data, [0, 2, 1, 2], [0, 2, 3, 4]), shape=(3, 3))
    np.testing.assert_array_equal(_values(pattern, matrix), np.eye(3))
    for value in (2.0, np.nan):
        matrix.data[1] = value
        with pytest.raises(ValueError, match=r"nonzero at \(0, 2\)"):
            hompack.find_zero(
                lambda x: x, np.ones(3), jac=lambda x: matrix, jac_sparsity=pattern
            )


def test_empty_pattern(method, linear_solver):
    """Solve a fixed-point problem whose Jacobian is zero."""
    empty = sparse.csr_array((2, 2))
    for jacobian in (None, lambda x: empty):
        result = hompack.find_fixed_point(
            lambda x: np.array([0.25, 0.5]),
            np.zeros(2),
            jac=jacobian,
            jac_sparsity=empty,
            linear_solver=linear_solver,
            method=method,
        )
        assert result.success
        np.testing.assert_allclose(result.x, [0.25, 0.5])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"jac_sparsity": np.eye(2)}, TypeError, "SciPy sparse"),
        ({"jac_sparsity": sparse.eye_array(3)}, ValueError, r"shape \(2, 2\)"),
        ({"jac_sparsity": sparse.csr_array((2, 3))}, ValueError, r"shape \(2, 2\)"),
        ({"linear_solver": "magic"}, ValueError, "Unknown linear solver"),
        ({"linear_solver": "iterative"}, ValueError, "requires `jac_sparsity`"),
    ],
)
def test_invalid_arguments(kwargs, error, match):
    """Reject invalid arguments."""
    with pytest.raises(error, match=match):
        hompack.find_zero(lambda x: x, [1.0, 1.0], **kwargs)


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (np.eye(2), TypeError, "sparse array or matrix, but got ndarray"),
        (sparse.eye_array(3), ValueError, r"shape \(2, 2\), but got \(3, 3\)"),
        (sparse.eye_array(2) * 1j, TypeError, "real values"),
    ],
)
def test_invalid_jacobian(value, error, match):
    """Reject invalid return values of the Jacobian."""
    pattern = sparse.eye_array(2)
    x0 = [1.0, 1.0]
    with pytest.raises(error, match=match):
        hompack.find_zero(lambda x: x, x0, jac=lambda x: value, jac_sparsity=pattern)
    with pytest.raises(error, match=match):
        hompack.track_curve(
            lambda a, lambda_, x: x - 1.0,
            x0,
            [0.0],
            jac=lambda a, lambda_, x: (np.zeros(2), value),
            jac_sparsity=pattern,
        )


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (sparse.eye_array(2), TypeError, r"\(drho_dlambda, drho_dx\)"),
        ((np.zeros(2),), TypeError, r"\(drho_dlambda, drho_dx\)"),
        ((np.zeros(3), sparse.eye_array(2)), ValueError, r"`drho_dlambda` with shape"),
        ((sparse.eye_array(2), np.zeros(2)), ValueError, r"`drho_dlambda` with shape"),
    ],
)
def test_invalid_curve_jacobian(value, error, match):
    """Reject invalid return values of the Jacobian of a curve."""
    with pytest.raises(error, match=match):
        hompack.track_curve(
            lambda a, lambda_, x: x - 1.0,
            [1.0, 1.0],
            [0.0],
            jac=lambda a, lambda_, x: value,
            jac_sparsity=sparse.eye_array(2),
        )


def test_sparse_jacobian_without_sparsity():
    """Explain how to use a sparse Jacobian."""
    with pytest.raises(TypeError, match="set `jac_sparsity`"):
        hompack.find_zero(lambda x: x, [1.0, 1.0], jac=lambda x: sparse.eye_array(2))
    with pytest.raises(TypeError, match="set `jac_sparsity`"):
        hompack.track_curve(
            lambda a, lambda_, x: x - 1.0,
            [1.0, 1.0],
            [0.0],
            jac=lambda a, lambda_, x: (np.zeros(2), sparse.eye_array(2)),
        )


def test_exceptions_are_propagated(method):
    """Propagate the exceptions raised by sparse Jacobians."""

    def fail(*args):
        raise ZeroDivisionError

    x0 = np.zeros(N)
    with pytest.raises(ZeroDivisionError):
        hompack.find_zero(f, x0, jac=fail, jac_sparsity=MATRIX, method=method)
    with warnings.catch_warnings(), pytest.raises(ZeroDivisionError):
        warnings.simplefilter("ignore", hompack.ToleranceWarning)
        hompack.track_curve(rho, x0, x0, jac=fail, jac_sparsity=MATRIX, method=method)


def test_numerical_failures(method, linear_solver):
    """Report failures in the status."""
    arguments = {
        "x0": np.zeros(N),
        "jac_sparsity": MATRIX,
        "linear_solver": linear_solver,
        "method": method,
    }
    result = hompack.find_zero(f, **arguments, max_steps=1)
    assert result.status is Status.STEP_LIMIT
    result = hompack.find_zero(lambda x: np.full(N, np.nan), **arguments)
    assert result.status is Status.NONFINITE


def test_singular_jacobian(method):
    """Detect a rank-deficient Jacobian with the direct solver."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hompack.ToleranceWarning)
        result = hompack.track_curve(
            lambda a, lambda_, x: np.array([x[0] - lambda_, 0.0]),
            [0.0, 0.0],
            [0.0],
            jac=lambda a, lambda_, x: (
                np.array([-1.0, 0.0]),
                sparse.csr_array(np.diag([1.0, 0.0])),
            ),
            jac_sparsity=sparse.eye_array(2),
            method=method,
        )
    assert result.status is Status.RANK_DEFICIENT_JACOBIAN


def test_every_status_has_a_message():
    """Describe every status."""
    from hompack._result import STATUS_MESSAGES

    assert set(STATUS_MESSAGES) == set(Status)


def test_threads(method):
    """Solve independent sparse problems concurrently."""
    barrier = threading.Barrier(4)

    def solve(target):
        barrier.wait()
        result = hompack.find_zero(
            lambda x: f(x - target), np.zeros(N), jac_sparsity=MATRIX, method=method
        )
        return result.x

    with ThreadPoolExecutor(max_workers=4) as executor:
        for target, x in enumerate(executor.map(solve, range(4))):
            np.testing.assert_allclose(x, EXACT + target, rtol=1e-7)


def test_scipy_types_match_the_protocol():
    """Accept SciPy arrays where a `SparseMatrix` is expected."""
    matrix: SparseMatrix = MATRIX
    assert Sparsity.from_matrix(matrix, N).nnz == 3 * N - 2
