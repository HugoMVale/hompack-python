"""Tests of the public solution functions."""

import signal
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from problems import brown_f, brown_jac, rho, rho_jac

import hompack
from hompack import NormalFlowOptions, Status


@pytest.mark.parametrize("jac", [None, brown_jac])
def test_find_zero(jac):
    """Find a zero with and without an analytic Jacobian."""
    result = hompack.find_zero(brown_f, np.zeros(5), jac=jac)
    assert result.success
    assert result.status is Status.SUCCESS
    assert result.message
    assert result.method == "normal-flow"
    assert result.lambda_ == pytest.approx(1.0)
    assert result.steps > 0
    assert result.arc_length > 0
    assert result.nfev > 0
    assert (result.njev > 0) is (jac is not None)
    assert (result.rtol, result.atol) == (1e-10, 1e-10)
    np.testing.assert_allclose(result.x, 1.0, rtol=1e-8)


def test_call_counts():
    """Check that `nfev` and `njev` are the numbers of calls."""
    calls = {"f": 0, "jac": 0}

    def f(x):
        calls["f"] += 1
        return brown_f(x)

    def jac(x):
        calls["jac"] += 1
        return brown_jac(x)

    result = hompack.find_zero(f, np.zeros(5), jac=jac)
    assert (result.nfev, result.njev) == (calls["f"], calls["jac"])


@pytest.mark.parametrize("jac", [None, lambda x: np.diag(-np.sin(x))])
def test_find_fixed_point(jac):
    """Find the fixed point of the cosine."""
    result = hompack.find_fixed_point(np.cos, [0.0, 0.5], jac=jac)
    assert result.success
    np.testing.assert_allclose(result.x, 0.7390851332151607, rtol=1e-8)


@pytest.mark.parametrize("jac", [None, rho_jac])
def test_track_curve(jac):
    """Track a curve with `dima` different from `n`."""
    a = np.array([1.0, 2.0])
    result = hompack.track_curve(rho, np.full(3, 1.0), a, jac=jac)
    assert result.success
    np.testing.assert_allclose(result.x, 3.0)


def test_jacobian_is_not_transposed():
    """Check the layout of non-symmetric Jacobians."""
    matrix = np.array([[2.0, 5.0], [0.0, 1.0]])
    points = []

    def jac(x):
        points.append(x)
        return matrix

    result = hompack.find_zero(lambda x: matrix @ (x - 1.0), [0.0, 0.0], jac=jac)
    assert result.success
    # With the exact Jacobian, a linear problem needs as many `jac` as `f` calls; a
    # transposed one would break Newton's iteration
    assert result.njev == result.nfev
    np.testing.assert_allclose(result.x, 1.0)


def test_scalar_and_list_values():
    """Accept a scalar `x0` and lists as return values."""
    result = hompack.find_zero(lambda x: [x[0] - 2], 0, jac=lambda x: [[1]])
    np.testing.assert_allclose(result.x, [2.0])


def test_arguments_are_copies():
    """Check that arrays kept or modified by `f` do not affect the solver."""
    x0 = np.zeros(2)
    seen = []

    def f(x):
        seen.append(x)
        value = x - 1.0
        x[:] = np.nan
        return value

    result = hompack.find_zero(f, x0)
    assert result.success
    assert seen[0] is not seen[1]
    np.testing.assert_array_equal(x0, 0.0)


def test_callback():
    """Check the data passed to the callback."""
    steps = []
    result = hompack.find_zero(brown_f, np.zeros(5), callback=steps.append)
    assert [s.step for s in steps] == list(range(1, result.steps + 1))
    assert np.all(np.diff([s.arc_length for s in steps]) > 0)
    assert steps[-1].lambda_ >= 1.0
    assert steps[0].x.shape == (5,)
    assert not np.array_equal(steps[0].x, steps[-1].x)


def test_callback_stops():
    """Stop a solve with `StopIteration`."""

    def stop(step):
        if step.step == 2:
            raise StopIteration

    result = hompack.find_zero(brown_f, np.zeros(5), callback=stop)
    assert result.status is Status.STOPPED
    assert not result.success
    assert result.steps == 2


class _Boom(Exception):
    pass


def _raise(*args):
    raise _Boom


@pytest.mark.parametrize(
    "solve",
    [
        lambda: hompack.find_zero(_raise, [0.0]),
        lambda: hompack.find_zero(brown_f, np.zeros(3), jac=_raise),
        lambda: hompack.find_zero(brown_f, np.zeros(3), callback=_raise),
        lambda: hompack.track_curve(_raise, [1.0], [1.0, 2.0]),
        lambda: hompack.track_curve(rho, [1.0], [1.0, 2.0], jac=_raise),
    ],
    ids=["f", "jac", "callback", "rho", "rho_jac"],
)
def test_exceptions_are_propagated(solve):
    """Propagate the exceptions raised by user functions."""
    with pytest.raises(_Boom):
        solve()


def test_no_calls_after_an_exception():
    """Stop at the first exception."""
    calls = 0

    def f(x):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise _Boom
        return brown_f(x)

    with pytest.raises(_Boom):
        hompack.find_zero(f, np.zeros(3))
    assert calls == 3


def test_interrupt_outside_user_code():
    """Do not lose a Ctrl+C received while no user function is running."""
    calls = 0

    class Value:
        def __array__(self, dtype=None, copy=None):
            # Converted after `f` has returned
            signal.raise_signal(signal.SIGINT)
            return np.array([-1.0])

    def f(x):
        nonlocal calls
        calls += 1
        return Value()

    handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        hompack.find_zero(f, [0.0])
    assert calls == 1
    assert signal.getsignal(signal.SIGINT) is handler


def test_interrupt_inside_user_code():
    """Interrupt a user function immediately."""
    reached = False

    def f(x):
        nonlocal reached
        signal.raise_signal(signal.SIGINT)
        reached = True
        return x

    with pytest.raises(KeyboardInterrupt):
        hompack.find_zero(f, [0.0])
    assert not reached


@pytest.mark.parametrize(
    ("f", "jac", "error", "match"),
    [
        (lambda x: x[:1], None, ValueError, r"`f` must return shape \(2,\)"),
        (lambda x: 1.0, None, ValueError, r"`f` must return shape \(2,\)"),
        (lambda x: x + 1j, None, TypeError, "`f` must return real"),
        (lambda x: x, lambda x: x, ValueError, r"`jac` must return shape \(2, 2\)"),
    ],
)
def test_invalid_return_values(f, jac, error, match):
    """Reject return values of the wrong shape or type."""
    with pytest.raises(error, match=match):
        hompack.find_zero(f, [1.0, 2.0], jac=jac)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"x0": []}, ValueError),
        ({"x0": [[0.0]]}, ValueError),
        ({"x0": [np.nan]}, ValueError),
        ({"x0": [1j]}, TypeError),
        ({"f": 1}, TypeError),
        ({"jac": 1}, TypeError),
        ({"callback": 1}, TypeError),
        ({"method": "magic"}, ValueError),
        ({"options": {}}, TypeError),
        ({"rtol": 0.0}, ValueError),
        ({"rtol": np.nan}, ValueError),
        ({"atol": -1.0}, ValueError),
        ({"max_steps": 0}, ValueError),
        ({"max_steps": 2**32}, ValueError),
        ({"max_steps": 1.5}, TypeError),
    ],
)
def test_invalid_arguments(kwargs, error):
    """Reject invalid arguments."""
    arguments = {"f": lambda x: x, "x0": [1.0]} | kwargs
    with pytest.raises(error):
        hompack.find_zero(**arguments)


@pytest.mark.parametrize("a", [None, [], [np.inf]])
def test_invalid_parameter_vector(a):
    """Reject an invalid parameter vector."""
    with pytest.raises((TypeError, ValueError)):
        hompack.track_curve(rho, [1.0], a)


def test_step_limit():
    """Report that the step limit was reached."""
    result = hompack.find_zero(brown_f, np.zeros(5), max_steps=1)
    assert result.status is Status.STEP_LIMIT
    assert result.steps == 1
    assert result.lambda_ < 1.0


def test_nonfinite():
    """Report non-finite function values."""
    result = hompack.find_zero(lambda x: np.full(1, np.nan), [0.0])
    assert result.status is Status.NONFINITE


def test_increased_tolerances():
    """Warn and continue if the tolerances cannot be achieved."""
    with pytest.warns(hompack.ToleranceWarning):
        result = hompack.find_zero(brown_f, np.zeros(5), rtol=1e-30, atol=0.0)
    assert result.rtol > 1e-30


def test_options():
    """Check that the options reach the library."""
    default = hompack.find_zero(brown_f, np.zeros(5))
    result = hompack.find_zero(
        brown_f, np.zeros(5), options=NormalFlowOptions(max_step=0.1)
    )
    assert result.success
    assert result.steps > default.steps


def test_all_options():
    """Accept every option."""
    options = NormalFlowOptions(
        track_rtol=1e-6,
        track_atol=1e-6,
        curvature_switch=0.0,
        ideal_contraction=0.4,
        ideal_residual=0.02,
        ideal_distance=0.4,
        min_step=1e-12,
        max_step=0.5,
        min_step_factor=0.2,
        max_step_factor=2.0,
        step_order=2.5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert hompack.find_zero(brown_f, np.zeros(5), options=options).success


@pytest.mark.parametrize(
    "kwargs",
    [{"max_step": 0.0}, {"step_order": np.inf}, {"curvature_switch": -1.0}],
)
def test_invalid_options(kwargs):
    """Reject invalid options."""
    with pytest.raises(ValueError):
        NormalFlowOptions(**kwargs)


def test_inconsistent_options():
    """Report the input errors detected by the library."""
    options = NormalFlowOptions(min_step=1.0, max_step=0.5)
    with pytest.raises(ValueError, match="hmin"):
        hompack.find_zero(brown_f, np.zeros(2), options=options)


def test_nested_solves():
    """Solve a problem inside the function of another one."""

    def f(x):
        return x - hompack.find_zero(lambda y: y - 2.0, [0.0]).x

    result = hompack.find_zero(f, [0.0])
    np.testing.assert_allclose(result.x, 2.0)


def test_threads():
    """Solve independent problems concurrently."""

    def solve(target):
        return hompack.find_zero(lambda x: x - target, np.zeros(20)).x

    with ThreadPoolExecutor(max_workers=4) as executor:
        for target, x in enumerate(executor.map(solve, range(20))):
            np.testing.assert_allclose(x, target, atol=1e-8)
