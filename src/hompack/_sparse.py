"""Sparse matrices, as produced by SciPy, without requiring SciPy to be installed."""

from dataclasses import dataclass
from typing import Any, Protocol, TypeGuard

import numpy as np
from numpy.typing import NDArray

_INT_MAX = 2**31 - 1


class SparseMatrix(Protocol):
    """Any sparse array or matrix of SciPy, for example a `scipy.sparse.csr_array`."""

    def tocsr(self) -> Any:
        """Convert to compressed sparse row format."""
        ...


def is_sparse(value: object) -> TypeGuard[SparseMatrix]:
    """Whether an object is a sparse matrix."""
    return callable(getattr(value, "tocsr", None))


def _canonical(matrix: SparseMatrix) -> Any:
    """Copy to CSR format with sorted columns and without repeated elements."""
    csr = matrix.tocsr().copy()
    csr.sum_duplicates()
    return csr


def _row_of_each_element(indptr: NDArray) -> NDArray[np.int64]:
    return np.repeat(np.arange(indptr.size - 1, dtype=np.int64), np.diff(indptr))


@dataclass(frozen=True, eq=False)
class Sparsity:
    """Positions of the nonzeros of a square matrix, in compressed sparse row format.

    The columns of a row are in increasing order, without repetitions.

    Parameters
    ----------
    n : int
        Order of the matrix.
    indptr : NDArray[np.int32]
        Position in `indices` of the first nonzero of each row, of shape `(n + 1,)`.
    indices : NDArray[np.int32]
        Column of each nonzero.
    keys : NDArray[np.int64]
        Position of each nonzero in the matrix stored by rows; it is increasing.
    """

    n: int
    indptr: NDArray[np.int32]
    indices: NDArray[np.int32]
    keys: NDArray[np.int64]

    @classmethod
    def from_matrix(cls, matrix: object, n: int) -> "Sparsity":
        """Create the pattern of the stored elements of a sparse matrix.

        Parameters
        ----------
        matrix : object
            Sparse matrix given by the user. Its values are ignored, even if zero.
        n : int
            Required order of the matrix.

        Returns
        -------
        Sparsity
            Sparsity pattern.
        """
        if not is_sparse(matrix):
            raise TypeError(
                "`jac_sparsity` must be a SciPy sparse array or matrix, but got "
                f"{type(matrix).__name__}."
            )
        csr = _canonical(matrix)
        if csr.shape != (n, n):
            raise ValueError(
                f"`jac_sparsity` must have shape {(n, n)}, but got {csr.shape}."
            )
        nnz = int(csr.indptr[-1])
        if nnz > _INT_MAX:
            raise ValueError(f"`jac_sparsity` can have at most {_INT_MAX} elements.")
        indptr = np.array(csr.indptr, dtype=np.int32)
        indices = np.array(csr.indices[:nnz], dtype=np.int32)
        return cls(n, indptr, indices, _row_of_each_element(indptr) * n + indices)

    @property
    def nnz(self) -> int:
        """Number of nonzeros."""
        return self.indices.size

    def values_of(self, matrix: object) -> NDArray:
        """Return the values of a Jacobian at the positions of the pattern.

        Parameters
        ----------
        matrix : object
            Value returned by the Jacobian function of the user. The elements that it does
            not store are zero.

        Returns
        -------
        NDArray
            Values in the order of `indices`, of shape `(nnz,)`.
        """
        n = self.n
        if not is_sparse(matrix):
            raise TypeError(
                "With `jac_sparsity`, `jac` must return the derivatives with respect to "
                f"`x` as a SciPy sparse array or matrix, but got {type(matrix).__name__}."
            )
        csr = matrix.tocsr()
        if csr.shape != (n, n):
            raise ValueError(
                f"`jac` must return a sparse matrix of shape {(n, n)}, but got "
                f"{csr.shape}."
            )
        # Usual case: the matrix has the same structure as the pattern
        if np.array_equal(csr.indptr, self.indptr):
            if np.array_equal(csr.indices[: self.nnz], self.indices):
                return csr.data[: self.nnz]

        csr = _canonical(csr)
        keys = _row_of_each_element(csr.indptr) * n + csr.indices
        position = np.searchsorted(self.keys, keys)
        inside = np.zeros(keys.size, dtype=bool)
        candidate = position < self.nnz
        inside[candidate] = self.keys[position[candidate]] == keys[candidate]
        outside = np.flatnonzero(~inside & (csr.data != 0))
        if outside.size > 0:
            row, column = divmod(int(keys[outside[0]]), n)
            raise ValueError(
                f"`jac` returned a nonzero at ({row}, {column}), which is not in "
                "`jac_sparsity`."
            )
        values = np.zeros(self.nnz, dtype=csr.data.dtype)
        values[position[inside]] = csr.data[inside]
        return values
