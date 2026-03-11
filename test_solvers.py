import numpy as np
import pytest
from solvers import cramer, gaussian, iterative, seidel

# Reference solutions computed with numpy.linalg.solve
SYSTEMS = [
    # (A, b, expected_x)
    (
        np.array([[2, 1], [5, 3]], dtype=float),
        np.array([8, 19], dtype=float),
        [5.0, -2.0],
    ),
    (
        np.array([[4, 2, -1], [5, 3, -2], [3, 2, -3]], dtype=float),
        np.array([1, 2, 0], dtype=float),
        list(np.linalg.solve([[4, 2, -1], [5, 3, -2], [3, 2, -3]], [1, 2, 0])),
    ),
    (
        np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float),
        np.array([6, 25, -11], dtype=float),
        list(np.linalg.solve([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], [6, 25, -11])),
    ),
]

SINGULAR = (
    np.array([[1, 2], [2, 4]], dtype=float),
    np.array([3, 6], dtype=float),
)

TOL = 1e-5


def approx(result, expected):
    return all(abs(r - e) < TOL for r, e in zip(result, expected))


# ── Cramer ────────────────────────────────────────────────────────────────────

class TestCramer:
    @pytest.mark.parametrize("A, b, expected", SYSTEMS)
    def test_correct(self, A, b, expected):
        result = cramer(A, b)
        assert isinstance(result, list), f"Expected list, got {type(result)}"
        assert approx(result, expected), f"{result} != {expected}"

    def test_singular_returns_error(self):
        A, b = SINGULAR
        result = cramer(A, b)
        assert isinstance(result, str), "Singular system should return error string"


# ── Gaussian ──────────────────────────────────────────────────────────────────

class TestGaussian:
    @pytest.mark.parametrize("A, b, expected", SYSTEMS)
    def test_correct(self, A, b, expected):
        result = gaussian(A, b)
        assert isinstance(result, list)
        assert approx(result, expected), f"{result} != {expected}"

    def test_singular_returns_error(self):
        A, b = SINGULAR
        result = gaussian(A, b)
        assert isinstance(result, str)


# ── Iterative (Jacobi-style) ──────────────────────────────────────────────────

class TestIterative:
    # Only diagonally dominant systems converge with this method
    def test_diagonally_dominant_2x2(self):
        A = np.array([[10, 2], [1, 8]], dtype=float)
        b = np.array([14, 9], dtype=float)
        expected = list(np.linalg.solve(A, b))
        result = iterative(A, b)
        assert isinstance(result, list)
        assert approx(result, expected), f"{result} != {expected}"

    def test_diagonally_dominant_3x3(self):
        A = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float)
        b = np.array([6, 25, -11], dtype=float)
        expected = list(np.linalg.solve(A, b))
        result = iterative(A, b)
        assert isinstance(result, list)
        assert approx(result, expected), f"{result} != {expected}"

    def test_zero_diagonal_returns_error(self):
        A = np.array([[0, 1], [1, 0]], dtype=float)
        b = np.array([1, 1], dtype=float)
        result = iterative(A, b)
        assert isinstance(result, str)


# ── Seidel ────────────────────────────────────────────────────────────────────

class TestSeidel:
    def test_diagonally_dominant_3x3(self):
        A = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float)
        b = np.array([6, 25, -11], dtype=float)
        expected = list(np.linalg.solve(A, b))
        result = seidel(A, b)
        assert isinstance(result, list)
        assert approx(result, expected), f"{result} != {expected}"

    def test_symmetric_positive_definite(self):
        A = np.array([[4, 1], [1, 3]], dtype=float)
        b = np.array([1, 2], dtype=float)
        expected = list(np.linalg.solve(A, b))
        result = seidel(A, b)
        assert isinstance(result, list)
        assert approx(result, expected), f"{result} != {expected}"


# ── Cross-method consistency ───────────────────────────────────────────────────

class TestConsistency:
    """All four methods should agree on the same system."""

    @pytest.mark.parametrize("A, b, _", SYSTEMS)
    def test_cramer_vs_gaussian(self, A, b, _):
        r_c = cramer(A, b)
        r_g = gaussian(A, b)
        assert isinstance(r_c, list) and isinstance(r_g, list)
        assert approx(r_c, r_g), f"Cramer={r_c} Gaussian={r_g}"
