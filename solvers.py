import numpy as np


def _det(m: np.ndarray) -> float:
    """Recursive determinant via cofactor expansion (own implementation, no np.linalg.det)."""
    if m.shape == (2, 2):
        return m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    total = 0.0
    for col in range(m.shape[1]):
        minor = np.delete(np.delete(m, 0, axis=0), col, axis=1)
        sign = 1 if col % 2 == 0 else -1
        total += sign * m[0, col] * _det(minor)
    return total


def cramer(A: np.ndarray, b: np.ndarray) -> list[float] | str:
    """
    Cramer's rule.
    Returns solution vector or error string if det(A) == 0.
    """
    D = _det(A)
    if D == 0:
        return "Метод Крамера неприменим: det(A) = 0"
    x = []
    for i in range(len(A)):
        Ai = A.copy()
        Ai[:, i] = b
        x.append(_det(Ai) / D)
    return x


def gaussian(A: np.ndarray, b: np.ndarray) -> list[float] | str:
    """
    Gaussian elimination with partial pivoting.
    Returns solution vector or error string.
    """
    n = len(b)
    Ab = np.hstack((A.astype(float), b.reshape(-1, 1).astype(float)))

    for i in range(n):
        # partial pivot
        max_row = i + int(np.argmax(np.abs(Ab[i:, i])))
        Ab[[i, max_row]] = Ab[[max_row, i]]

        if Ab[i, i] == 0:
            return "Система не имеет единственного решения (вырожденная матрица)"

        for k in range(i + 1, n):
            factor = Ab[k, i] / Ab[i, i]
            Ab[k, i:] -= factor * Ab[i, i:]

    # back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i + 1:n], x[i + 1:n])) / Ab[i, i]
    return x.tolist()


def iterative(A: np.ndarray, b: np.ndarray,
              tol: float = 1e-9, max_iter: int = 10_000) -> list[float] | str:
    """
    Simple iteration method (Jacobi-style).
    Converges if A is strictly diagonally dominant.
    """
    diag = A.diagonal()
    if np.any(diag == 0):
        return "Метод итерации неприменим: нулевой диагональный элемент"

    alpha = -(A / diag.reshape(-1, 1))
    np.fill_diagonal(alpha, 0)
    beta = b / diag

    x = b.astype(float).copy()
    for _ in range(max_iter):
        x_new = beta + alpha @ x
        if np.max(np.abs(x_new - x)) < tol:
            return x_new.tolist()
        x = x_new
    return "Метод итерации не сошёлся за отведённое число итераций"


def seidel(A: np.ndarray, b: np.ndarray,
           tol: float = 1e-9, max_iter: int = 10_000) -> list[float] | str:
    """
    Gauss–Seidel method.
    """
    C = A.T @ A
    d = A.T @ b
    diag = C.diagonal()
    if np.any(diag == 0):
        return "Метод Зейделя неприменим: нулевой диагональный элемент"

    alpha = -(C / diag.reshape(-1, 1))
    np.fill_diagonal(alpha, 0)
    beta = d / diag

    L = np.tril(alpha)
    U = np.triu(alpha)
    E = np.eye(alpha.shape[0])

    try:
        inv_EL = np.linalg.inv(E - L)
    except np.linalg.LinAlgError:
        return "Метод Зейделя неприменим: матрица вырождена"

    x = b.astype(float).copy()
    for _ in range(max_iter):
        x_new = inv_EL @ U @ x + inv_EL @ beta
        if np.max(np.abs(x_new - x)) < tol:
            return x_new.tolist()
        x = x_new
    return "Метод Зейделя не сошёлся за отведённое число итераций"
