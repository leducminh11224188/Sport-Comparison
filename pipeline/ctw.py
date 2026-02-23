"""
GĐ3: CTW Alignment — Canonical Time Warping
Căn chỉnh hai chuỗi thời gian X (expert) và Y (user)
bằng CCA lặp + DTW warping path.

Tối ưu: _dtw() được biên dịch bằng Numba JIT (@njit, cache=True)
→ speedup ~25-40x so với Python thuần.
Yêu cầu: pip install numba
"""
import numpy as np
from scipy.linalg import svd
from numba import njit
from config import CTW_N_ITER, CTW_N_COMPONENTS


# ─── DTW (Numba JIT) ──────────────────────────────────────────────────────────

@njit(cache=True)
def _dtw_cost(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Tính ma trận cost DTW.
    X: (Tx, D), Y: (Ty, D)
    Trả về: D matrix (Tx, Ty)

    Được biên dịch bằng Numba JIT — lần đầu chạy tốn ~1-2s compile,
    các lần sau cache lại (cache=True) nên gần như tức thì.
    """
    Tx = X.shape[0]
    Ty = Y.shape[0]
    D = np.full((Tx, Ty), np.inf)

    # i=0, j=0
    diff = X[0] - Y[0]
    D[0, 0] = np.sqrt(np.dot(diff, diff))

    # i=0
    for j in range(1, Ty):
        diff = X[0] - Y[j]
        D[0, j] = np.sqrt(np.dot(diff, diff)) + D[0, j - 1]

    # j=0
    for i in range(1, Tx):
        diff = X[i] - Y[0]
        D[i, 0] = np.sqrt(np.dot(diff, diff)) + D[i - 1, 0]

    # fill rest
    for i in range(1, Tx):
        for j in range(1, Ty):
            diff = X[i] - Y[j]
            cost = np.sqrt(np.dot(diff, diff))
            prev = min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            D[i, j] = cost + prev

    return D


def _dtw(X: np.ndarray, Y: np.ndarray) -> tuple:
    """
    X: (Tx, D), Y: (Ty, D)
    Trả về (cost_matrix, path) — path là list of (i, j)
    """
    D = _dtw_cost(X, Y)
    Tx, Ty = D.shape

    # Backtrack path
    path = []
    i, j = Tx - 1, Ty - 1
    while i > 0 or j > 0:
        path.append((i, j))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            step = np.argmin(np.array([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
            if step == 0:
                i, j = i - 1, j - 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
    path.append((0, 0))
    path.reverse()
    return D, path


def _warp_sequence(seq: np.ndarray, path: list, which: str) -> np.ndarray:
    """
    Kéo dài chuỗi theo warping path.
    which='x' dùng chỉ số i; which='y' dùng chỉ số j.
    """
    idx = 0 if which == 'x' else 1
    indices = [p[idx] for p in path]
    return seq[indices]


def _cca_project(X: np.ndarray, Y: np.ndarray, n_components: int):
    """
    Tính ma trận chiếu CCA đơn giản qua SVD cross-covariance.
    Trả về (Vx, Vy) — ma trận chiếu (D, n_components).
    """
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    C = Xc.T @ Yc  # (Dx, Dy)
    U, s, Vt = svd(C, full_matrices=False)
    k = min(n_components, len(s))
    Vx = U[:, :k]
    Vy = Vt[:k, :].T
    return Vx, Vy


def ctw_align(X: np.ndarray, Y: np.ndarray,
              n_iter: int = CTW_N_ITER,
              n_components: int = CTW_N_COMPONENTS) -> dict:
    """
    Canonical Time Warping.
    X: (Tx, D) — expert features
    Y: (Ty, D) — user features
    Trả về dict:
        aligned_X  : (L, D) warped expert
        aligned_Y  : (L, D) warped user
        path       : list of (i, j)
        convergence: list of float (cost per iter)
        Vx, Vy     : CCA projection matrices
    """
    convergence = []
    path = None
    Vx = Vy = None

    # Khởi tạo: uniform warp
    Tx, Ty = len(X), len(Y)
    xi = np.linspace(0, Tx - 1, Ty).astype(int)
    X_w = X[xi]  # (Ty, D)
    Y_w = Y      # khởi tạo Y_w = Y để iter đầu dùng Y gốc

    for _ in range(n_iter):
        if len(X_w) < 2 or len(Y_w) < 2:
            break
        # Dùng Y_w (không phải Y gốc) để X_w và Y_w luôn cùng số row
        Vx, Vy = _cca_project(X_w, Y_w, n_components)
        Xp = X_w @ Vx   # (L, k)
        Yp = Y_w @ Vy   # (L, k)

        # DTW trong không gian chiếu (Numba JIT)
        D_mat, path = _dtw(Xp, Yp)
        cost = D_mat[-1, -1]
        convergence.append(float(cost))

        # Warp lại từ X_w/Y_w (cùng độ dài với Xp/Yp) không phải X/Y gốc
        # → đảm bảo indices luôn trong range
        X_w = _warp_sequence(X_w, path, 'x')
        Y_w = _warp_sequence(Y_w, path, 'y')

    aligned_X = X_w
    aligned_Y = Y_w

    return {
        "aligned_X":   aligned_X,
        "aligned_Y":   aligned_Y,
        "path":        path,
        "convergence": convergence,
        "Vx": Vx,
        "Vy": Vy,
    }
