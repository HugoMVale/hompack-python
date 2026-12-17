"""Tests of the public solution functions."""

import signal
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from problems import brown_f, brown_jac, rho, rho_jac

import hompack
from hompack import NormalFlowOptions, OdeOptions, QuasiNewtonOptions, Status

METHODS = ["normal-flow", "ode", "quasi-newton"]


@pytest.fixture(params=METHODS)
def method(request):
    """Name of each solution method."""
    return request.param


@pytest.mark.parametrize("jac", [None, brown_jac])
def test_find_zero(jac, method):
    """Find a zero with and without an analytic Jacobian."""
    result = hompack.find_zero(brown_f, np.zeros(5), jac=jac, method=method)
    assert result.success
    assert result.status is Status.SUCCESS
    assert result.message
    assert result.method == method
    assert result.lambda_ == pytest.approx(1.0)
    assert result.steps > 0
    assert result.arc_length > 0
    assert result.nfev > 0
    assert (result.njev > 0) is (jac is not None)
    assert (result.rtol, result.atol) == (1e-10, 1e-10)
    np.testing.assert_allclose(result.x, 1.0, rtol=1e-8)


def test_call_counts(method):
    """Check that `nfev` and `njev` are the numbers of calls."""
    calls = {"f": 0, "jac": 0}

    def f(x):
        calls["f"] += 1
        return brown_f(x)

    def jac(x):
        calls["jac"] += 1
        return brown_jac(x)

    result = hompack.find_zero(f, np.zeros(5), jac=jac, method=method)
    assert (result.nfev, result.njev) == (calls["f"], calls["jac"])


@pytest.mark.parametrize("jac", [None, lambda x: np.diag(-np.sin(x))])
def test_find_fixed_point(jac, method):
    """Find the fixed point of the cosine."""
    result = hompack.find_fixed_point(np.cos, [0.0, 0.5], jac=jac, method=method)
    assert result.success
    np.testing.assert_allclose(result.x, 0.7390851332151607, rtol=1e-8)


@pytest.mark.parametrize("jac", [None, rho_jac])
def test_track_curve(jac, method):
    """Track a curve with `dima` different from `n`."""
    a = np.array([1.0, 2.0])
    result = hompack.track_curve(rho, np.full(3, 1.0), a, jac=jac, method=method)
    assert result.success
    np.testing.assert_allclose(result.x, 3.0)


def test_jacobian_is_not_transposed(method):
    """Check the layout of non-symmetric Jacobians."""
    matrix = np.array([[2.0, 5.0], [0.0, 1.0]])
    points = []

    def jac(x):
        points.append(x)
        return matrix

    result = hompack.find_zero(
        lambda x: matrix @ (x - 1.0), [0.0, 0.0], jac=jac, method=method
    )
    assert result.success
    # With the exact Jacobian, a linear problem needs as many `jac` as `f` calls in
    # Newton's iteration, which a transposed one would break
    if method == "normal-flow":
        assert result.njev == result.nfev
    np.testing.assert_allclose(result.x, 1.0)


def test_curve_jacobian_layout(method):
    """Follow the same path with a non-symmetric Jacobian as with finite differences."""
    matrix = np.array([[2.0, 5.0], [0.0, 1.0]])
    slope = np.array([3.0, -1.0])

    def curve(a, lambda_, x):
        return matrix @ (x - a) + lambda_**2 * slope

    def jac(a, lambda_, x):
        return 2 * lambda_ * slope, matrix

    x0 = [1.0, 2.0]
    exact = hompack.track_curve(curve, x0, x0, jac=jac, method=method)
    approximate = hompack.track_curve(curve, x0, x0, method=method)
    assert exact.success
    np.testing.assert_allclose(exact.x, x0 - np.linalg.solve(matrix, slope), rtol=1e-6)
    np.testing.assert_allclose(exact.arc_length, approximate.arc_length, rtol=1e-5)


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


def test_callback(method):
    """Check the data passed to the callback."""
    steps = []
    result = hompack.find_zero(brown_f, np.zeros(5), callback=steps.append, method=method)
    assert [s.step for s in steps] == list(range(1, result.steps + 1))
    assert steps[-1].nfev <= result.nfev
    assert steps[-1].njev <= result.njev
    assert steps[-1].nfev > steps[0].nfev
    assert steps[-1].arc_length > steps[0].arc_length
    assert steps[-1].lambda_ >= 1.0
    assert steps[0].x.shape == (5,)
    assert not np.array_equal(steps[0].x, steps[-1].x)


def test_callback_stops(method):
    """Stop a solve with `StopIteration`."""

    def stop(step):
        if step.step == 2:
            raise StopIteration

    result = hompack.find_zero(brown_f, np.zeros(5), callback=stop, method=method)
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
        lambda m: hompack.find_zero(_raise, [0.0], method=m),
        lambda m: hompack.find_zero(brown_f, np.zeros(3), jac=_raise, method=m),
        lambda m: hompack.find_zero(brown_f, np.zeros(3), callback=_raise, method=m),
        lambda m: hompack.track_curve(_raise, [1.0], [1.0, 2.0], method=m),
        lambda m: hompack.track_curve(rho, [1.0], [1.0, 2.0], jac=_raise, method=m),
    ],
    ids=["f", "jac", "callback", "rho", "rho_jac"],
)
def test_exceptions_are_propagated(solve, method):
    """Propagate the exceptions raised by user functions."""
    with pytest.raises(_Boom):
        solve(method)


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
    ("value", "error", "match"),
    [
        (np.zeros((2, 3)), TypeError, r"tuple `\(drho_dlambda, drho_dx\)`"),
        ((np.zeros(2),), TypeError, r"tuple `\(drho_dlambda, drho_dx\)`"),
        ((np.zeros((2, 1)), np.eye(2)), ValueError, r"`drho_dlambda` with shape \(2,\)"),
        ((np.zeros(2), np.eye(3)), ValueError, r"`drho_dx` with shape \(2, 2\)"),
        ((np.zeros(2), 1j * np.eye(2)), TypeError, "`drho_dx` with real values"),
    ],
)
def test_invalid_curve_jacobian(value, error, match):
    """Reject invalid return values of the Jacobian of a curve."""
    with pytest.raises(error, match=match):
        hompack.track_curve(rho, [1.0, 1.0], [1.0, 2.0], jac=lambda a, lambda_, x: value)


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


def test_step_limit(method):
    """Report that the step limit was reached."""
    result = hompack.find_zero(brown_f, np.zeros(5), max_steps=1, method=method)
    assert result.status is Status.STEP_LIMIT
    assert result.steps == 1
    assert result.lambda_ < 1.0


def test_nonfinite(method):
    """Report non-finite function values."""
    result = hompack.find_zero(lambda x: np.full(1, np.nan), [0.0], method=method)
    assert result.status is Status.NONFINITE


def test_increased_tolerances(method):
    """Warn and continue if the tolerances cannot be achieved."""
    with pytest.warns(hompack.ToleranceWarning):
        result = hompack.find_zero(
            brown_f,
            np.zeros(5),
            rtol=1e-30,
            atol=0.0,
            method=method,
            options=OdeOptions(track_tol=1e-6) if method == "ode" else None,
        )
    assert result.rtol > 1e-30


def test_options():
    """Check that the options reach the library."""
    default = hompack.find_zero(brown_f, np.zeros(5), method="normal-flow")
    result = hompack.find_zero(
        brown_f, np.zeros(5), method="normal-flow", options=NormalFlowOptions(hmax=0.1)
    )
    assert result.success
    assert result.steps > default.steps


def test_default_method():
    """Check that all solution functions use the quasi-Newton method by default."""
    results = [
        hompack.find_zero(brown_f, np.zeros(5)),
        hompack.find_fixed_point(np.cos, [0.0]),
        hompack.track_curve(rho, [1.0], [1.0, 2.0]),
    ]
    assert all(result.method == "quasi-newton" for result in results)


@pytest.mark.parametrize(
    ("method", "options"),
    [
        (
            "normal-flow",
            NormalFlowOptions(
                track_rtol=1e-6,
                track_atol=1e-6,
                cursw=0.0,
                lideal=0.4,
                rideal=0.02,
                dideal=0.4,
                hmin=1e-12,
                hmax=0.5,
                bmin=0.2,
                bmax=2.0,
                p=2.5,
            ),
        ),
        ("ode", OdeOptions(track_tol=1e-6)),
        (
            "quasi-newton",
            QuasiNewtonOptions(
                track_rtol=1e-6,
                track_atol=1e-6,
                hmin=1e-12,
                hmax=0.5,
                bmin=0.2,
                bmax=2.0,
            ),
        ),
    ],
)
def test_all_options(method, options):
    """Accept every option."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = hompack.find_zero(brown_f, np.zeros(5), method=method, options=options)
    assert result.success


@pytest.mark.parametrize(
    ("options_type", "kwargs"),
    [
        (NormalFlowOptions, {"hmax": 0.0}),
        (NormalFlowOptions, {"p": np.inf}),
        (NormalFlowOptions, {"cursw": -1.0}),
        (OdeOptions, {"track_tol": 0.0}),
        (QuasiNewtonOptions, {"bmax": np.nan}),
    ],
)
def test_invalid_options(options_type, kwargs):
    """Reject invalid options."""
    with pytest.raises(ValueError):
        options_type(**kwargs)


def test_options_of_another_method():
    """Reject the options of another method."""
    with pytest.raises(TypeError, match="OdeOptions"):
        hompack.find_zero(brown_f, np.zeros(2), method="ode", options=NormalFlowOptions())


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("normal-flow", NormalFlowOptions(hmin=1.0, hmax=0.5)),
        ("quasi-newton", QuasiNewtonOptions(hmin=1.0, hmax=0.5)),
    ],
)
def test_inconsistent_options(method, options):
    """Report the input errors detected by the library."""
    with pytest.raises(ValueError, match="hmin"):
        hompack.find_zero(brown_f, np.zeros(2), method=method, options=options)


def test_ode_tolerance():
    """Use the stricter tolerance, and warn if both are given and differ."""
    with pytest.warns(hompack.IgnoredOptionWarning, match="stricter"):
        result = hompack.find_zero(
            brown_f, np.zeros(3), method="ode", rtol=1e-6, atol=1e-8
        )
    assert (result.rtol, result.atol) == (1e-8, 1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = hompack.find_zero(brown_f, np.zeros(3), method="ode", rtol=1e-6)
        assert (result.rtol, result.atol) == (1e-6, 1e-6)
        hompack.find_zero(brown_f, np.zeros(3), method="ode", rtol=1e-6, atol=0.0)
        hompack.find_zero(brown_f, np.zeros(3), method="ode", rtol=1e-6, atol=1e-6)


def test_update_a_missing_warns():
    """Warn that tolerances are not guaranteed for the `ode` curve without `update_a`."""
    with pytest.warns(hompack.ToleranceWarning, match="update_a"):
        hompack.track_curve(rho, [1.0], [1.0, 2.0], method="ode")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hompack.track_curve(
            rho, [1.0], [1.0, 2.0], method="ode", update_a=lambda a, lambda_, x: a
        )


def test_update_a():
    """Update the parameters of the curve with the `ode` method only."""
    calls = []

    def update_a(a, lambda_, x):
        calls.append(lambda_)
        return a

    a = [1.0, 2.0]
    result = hompack.track_curve(rho, [1.0], a, method="ode", update_a=update_a)
    assert result.success
    np.testing.assert_allclose(result.x, 3.0)
    assert calls
    assert a == [1.0, 2.0]
    for method in ("normal-flow", "quasi-newton"):
        with pytest.raises(ValueError, match="update_a"):
            hompack.track_curve(rho, [1.0], a, method=method, update_a=update_a)
    with pytest.raises(TypeError):
        hompack.track_curve(rho, [1.0], a, method="ode", update_a=1)  # type: ignore[arg-type]


def test_update_a_changes_the_parameters():
    """Pass the updated parameters to `rho`, and check the shape returned."""
    seen = []

    def rho_a(a, lambda_, x):
        seen.append(a.copy())
        return x - a[0] * lambda_

    result = hompack.track_curve(
        rho_a, [0.0], [1.0], method="ode", update_a=lambda a, lambda_, x: a
    )
    assert result.success
    assert all(a[0] == 1.0 for a in seen)
    with pytest.raises(ValueError, match=r"`update_a` must return shape \(1,\)"):
        hompack.track_curve(
            rho_a, [0.0], [1.0], method="ode", update_a=lambda a, lambda_, x: [1, 2]
        )
    with pytest.raises(_Boom):
        hompack.track_curve(rho_a, [0.0], [1.0], method="ode", update_a=_raise)


def test_nested_solves():
    """Solve a problem inside the function of another one."""

    def f(x):
        return x - hompack.find_zero(lambda y: y - 2.0, [0.0]).x

    result = hompack.find_zero(f, [0.0])
    np.testing.assert_allclose(result.x, 2.0)


def test_threads(method):
    """Solve independent problems concurrently."""

    def solve(target):
        return hompack.find_zero(lambda x: x - target, np.zeros(20), method=method).x

    with ThreadPoolExecutor(max_workers=4) as executor:
        for target, x in enumerate(executor.map(solve, range(20))):
            np.testing.assert_allclose(x, target, atol=1e-8)
