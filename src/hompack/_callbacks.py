"""Bridge between the Python functions of the user and the C callbacks of HOMPACK."""

import contextlib
import ctypes
import signal
import threading
from collections.abc import Callable, Generator
from types import FrameType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hompack._result import Step
from hompack._sparse import Sparsity, is_sparse

_DOUBLE_P = ctypes.POINTER(ctypes.c_double)

# Signatures of `hompack.h`. The `data` pointer is unused: Python closures hold the state.
F_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, _DOUBLE_P, _DOUBLE_P, ctypes.c_void_p)
FJAC_FN = F_FN
FJACS_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,  # n
    ctypes.c_int,  # nnz
    _DOUBLE_P,  # x
    _DOUBLE_P,  # values
    ctypes.c_void_p,
)
RHO_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,  # n
    ctypes.c_int,  # dima
    _DOUBLE_P,  # a
    ctypes.c_double,  # lambda
    _DOUBLE_P,  # x
    _DOUBLE_P,  # v
    ctypes.c_void_p,
)
RHOJAC_FN = RHO_FN
RHOJACS_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,  # n
    ctypes.c_int,  # dima
    ctypes.c_int,  # nnz
    _DOUBLE_P,  # a
    ctypes.c_double,  # lambda
    _DOUBLE_P,  # x
    _DOUBLE_P,  # values
    _DOUBLE_P,  # drho_dlambda
    ctypes.c_void_p,
)
RHOA_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,  # n
    ctypes.c_int,  # dima
    _DOUBLE_P,  # a (in/out)
    ctypes.c_double,  # lambda
    _DOUBLE_P,  # x
    ctypes.c_void_p,
)
MONITOR_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,  # n
    ctypes.c_int,  # step
    ctypes.c_int,  # nfev
    ctypes.c_int,  # njev
    ctypes.c_double,  # arc length
    ctypes.c_double,  # lambda
    _DOUBLE_P,  # x
    ctypes.c_void_p,
)


def _copy(pointer, size: int) -> NDArray[np.float64]:
    """Copy a C array, which is only valid during the callback."""
    return np.ctypeslib.as_array(pointer, shape=(size,)).copy()


def _store(value: ArrayLike, pointer, shape: tuple[int, ...], source: str) -> None:
    """Validate the value returned by a user function and write it to a C array.

    Matrices are written in column-major order. `source` is the beginning of the error
    messages, e.g. "`f` must return".
    """
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{source} shape {shape}, but got {array.shape}.")
    if not np.can_cast(array.dtype, np.float64, casting="same_kind"):
        raise TypeError(f"{source} real values, but got {array.dtype}.")
    np.ctypeslib.as_array(pointer, shape=shape[::-1]).T[...] = array


def _store_dense(
    value: ArrayLike, pointer, n: int, source: str = "`jac` must return"
) -> None:
    """Validate a dense square Jacobian and write it to a C array."""
    if is_sparse(value):
        raise TypeError(
            "`jac` must not return a sparse matrix; to allow it, set `jac_sparsity`."
        )
    _store(value, pointer, (n, n), source)


def _store_sparse(value: object, pointer, sparsity: Sparsity) -> None:
    """Validate a sparse Jacobian and write its nonzeros to a C array."""
    nonzeros = sparsity.values_of(value)
    if sparsity.nnz > 0:  # otherwise, the pointer can be null
        _store(nonzeros, pointer, (sparsity.nnz,), "`jac` must return")


def _split_rhojac(value: object) -> tuple:
    """Validate that the Jacobian of a homotopy map is a pair of derivatives."""
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("`jac` must return a tuple `(drho_dlambda, drho_dx)`.")
    return value


def _store_drho_dlambda(value: ArrayLike, pointer, n: int) -> None:
    """Validate the derivative with respect to `lambda_` and write it to a C array."""
    _store(value, pointer, (n,), "`jac` must return `drho_dlambda` with")


class Bridge:
    """C callbacks for one solve.

    An exception must not cross the library, and `ctypes` would otherwise discard it and
    report success. Each callback therefore stores the exception and returns nonzero, and
    `raise_pending` re-raises it once the library has returned.

    The instance must be kept alive for as long as the library may call the callbacks.
    """

    def __init__(self) -> None:
        self._error: BaseException | None = None
        self._in_user_code = False
        self._interrupt: Callable[[], object] | None = None

    def _run(self, body: Callable[[], None]) -> int:
        try:
            if self._interrupt is not None:
                interrupt, self._interrupt = self._interrupt, None
                interrupt()
            body()
        except BaseException as error:
            self._error = error
            return 1
        return 0

    def _call_user(self, function: Callable, *args):
        self._in_user_code = True
        try:
            return function(*args)
        finally:
            self._in_user_code = False

    def f(self, function: Callable) -> ctypes._CFuncPtr:
        """Wrap `f(x)`."""

        def callback(n, x, v, _data):
            def body():
                _store(self._call_user(function, _copy(x, n)), v, (n,), "`f` must return")

            return self._run(body)

        return F_FN(callback)

    def fjac(self, function: Callable | None) -> ctypes._CFuncPtr:
        """Wrap the Jacobian of `f`; return a null pointer if `function` is None."""
        if function is None:
            return FJAC_FN()

        def callback(n, x, jac, _data):
            def body():
                _store_dense(self._call_user(function, _copy(x, n)), jac, n)

            return self._run(body)

        return FJAC_FN(callback)

    def fjacs(self, function: Callable | None, sparsity: Sparsity) -> ctypes._CFuncPtr:
        """Wrap the sparse Jacobian of `f`; see `fjac`."""
        if function is None:
            return FJACS_FN()

        def callback(n, _nnz, x, values, _data):
            def body():
                _store_sparse(self._call_user(function, _copy(x, n)), values, sparsity)

            return self._run(body)

        return FJACS_FN(callback)

    def rho(self, function: Callable) -> ctypes._CFuncPtr:
        """Wrap `rho(a, lambda_, x)`."""

        def callback(n, dima, a, lambda_, x, v, _data):
            def body():
                value = self._call_user(function, _copy(a, dima), lambda_, _copy(x, n))
                _store(value, v, (n,), "`rho` must return")

            return self._run(body)

        return RHO_FN(callback)

    def rhojac(self, function: Callable | None) -> ctypes._CFuncPtr:
        """Wrap the Jacobian of `rho`; return a null pointer if `function` is None."""
        if function is None:
            return RHOJAC_FN()

        def callback(n, dima, a, lambda_, x, jac, _data):
            def body():
                value = self._call_user(function, _copy(a, dima), lambda_, _copy(x, n))
                drho_dlambda, drho_dx = _split_rhojac(value)
                # Column-major matrix of shape (n, n + 1): d/dlambda is its first column
                offset = n * ctypes.sizeof(ctypes.c_double)
                jac_x = ctypes.cast(ctypes.byref(jac.contents, offset), _DOUBLE_P)
                _store_drho_dlambda(drho_dlambda, jac, n)
                _store_dense(drho_dx, jac_x, n, "`jac` must return `drho_dx` with")

            return self._run(body)

        return RHOJAC_FN(callback)

    def rhojacs(self, function: Callable | None, sparsity: Sparsity) -> ctypes._CFuncPtr:
        """Wrap the sparse Jacobian of `rho`; see `rhojac`."""
        if function is None:
            return RHOJACS_FN()

        def callback(n, dima, _nnz, a, lambda_, x, values, drho_dlambda, _data):
            def body():
                value = self._call_user(function, _copy(a, dima), lambda_, _copy(x, n))
                dlambda, drho_dx = _split_rhojac(value)
                _store_drho_dlambda(dlambda, drho_dlambda, n)
                _store_sparse(drho_dx, values, sparsity)

            return self._run(body)

        return RHOJACS_FN(callback)

    def rhoa(self, function: Callable | None) -> ctypes._CFuncPtr:
        """Wrap `update_a(a, lambda_, x)`; return a null pointer if `function` is None."""
        if function is None:
            return RHOA_FN()

        def callback(n, dima, a, lambda_, x, _data):
            def body():
                value = self._call_user(function, _copy(a, dima), lambda_, _copy(x, n))
                _store(value, a, (dima,), "`update_a` must return")

            return self._run(body)

        return RHOA_FN(callback)

    def monitor(self, function: Callable[[Step], object] | None) -> ctypes._CFuncPtr:
        """Wrap the step callback; return a null pointer if `function` is None."""
        if function is None:
            return MONITOR_FN()

        def callback(n, step, nfev, njev, arc_length, lambda_, x, _data):
            stop = False

            def body():
                nonlocal stop
                point = Step(_copy(x, n), lambda_, arc_length, step, nfev, njev)
                try:
                    self._call_user(function, point)
                except StopIteration:
                    stop = True

            return self._run(body) or int(stop)

        return MONITOR_FN(callback)

    @contextlib.contextmanager
    def deferred_interrupts(self) -> Generator[None]:
        """Keep Ctrl+C working while the library is running.

        Python runs signal handlers between two bytecode instructions. A signal received
        while the library is running would be handled at the entry of the next callback,
        before its `try` block, and `ctypes` would discard the `KeyboardInterrupt`.
        Outside user code, the signal is therefore held back until it can be raised
        safely.
        """
        previous = signal.getsignal(signal.SIGINT)
        in_main_thread = threading.current_thread() is threading.main_thread()
        if not (in_main_thread and callable(previous)):
            yield
            return

        def handler(signum: int, frame: FrameType | None) -> None:
            if self._in_user_code:
                previous(signum, frame)
            else:
                self._interrupt = lambda: previous(signum, frame)

        signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)
            # Deliver a signal received after the last callback
            if self._interrupt is not None:
                interrupt, self._interrupt = self._interrupt, None
                interrupt()

    def raise_pending(self) -> None:
        """Re-raise the exception raised inside a callback, if any."""
        if self._error is not None:
            error, self._error = self._error, None
            raise error
