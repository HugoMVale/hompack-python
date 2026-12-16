"""Loading of the bundled HOMPACK shared library."""

import ctypes
import functools
import importlib.resources
import os
import shutil
import sys
from pathlib import Path

ABI_VERSION = 2
"""Version of the C ABI mirrored by the `ctypes` declarations of this package."""


def _library_name() -> str:
    if sys.platform == "win32":
        return "hompack.dll"
    if sys.platform == "darwin":
        return "libhompack.dylib"
    return "libhompack.so"


def _open_library(path: Path) -> ctypes.CDLL:
    # In a development build on Windows, the Fortran runtime DLLs are next to the compiler
    if sys.platform == "win32":
        compiler = shutil.which("gfortran")
        if compiler is not None:
            with os.add_dll_directory(str(Path(compiler).parent)):
                return ctypes.CDLL(str(path))
    return ctypes.CDLL(str(path))


@functools.cache
def load_library() -> ctypes.CDLL:
    """Load the HOMPACK shared library and check its ABI version.

    Returns
    -------
    ctypes.CDLL
        The library. It is loaded only once per process.

    Raises
    ------
    ImportError
        If the library implements a different C ABI than the one this package expects.
    """
    # `importlib.resources` also resolves files of editable installs
    resource = importlib.resources.files("hompack") / _library_name()
    with importlib.resources.as_file(resource) as path:
        library = _open_library(path)

    library.hompack_abi_version.argtypes = []
    library.hompack_abi_version.restype = ctypes.c_int
    version = library.hompack_abi_version()
    if version != ABI_VERSION:
        raise ImportError(
            f"The HOMPACK library has ABI version {version}, but this package requires "
            f"version {ABI_VERSION}."
        )
    return library
