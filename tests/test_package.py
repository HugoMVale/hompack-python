"""Tests of the package metadata and of the native library."""

import doctest
import importlib.resources

import pytest

import hompack
from hompack import _native, _solve


def test_version():
    """Check that the package version is available."""
    assert hompack.__version__ is not None


def test_public_names():
    """Check that all names in `__all__` exist."""
    assert all(hasattr(hompack, name) for name in hompack.__all__)


def test_package_is_typed():
    """Check that the package ships the PEP 561 marker."""
    assert (importlib.resources.files("hompack") / "py.typed").is_file()


def test_native_library_loads():
    """Check that the native library has the expected ABI version."""
    assert _native.load_library().hompack_abi_version() == _native.ABI_VERSION


def test_abi_mismatch_is_rejected(monkeypatch):
    """Check that a library with another ABI version is not used."""
    monkeypatch.setattr(_native, "ABI_VERSION", -1)
    with pytest.raises(ImportError, match="ABI version"):
        _native.load_library.__wrapped__()


def test_docstring_examples():
    """Run the examples of the public functions."""
    result = doctest.testmod(_solve)
    assert result.attempted > 0
    assert result.failed == 0
