"""
GĐ2: Preprocessing — One Euro Filter + Feature Extraction
Đầu vào : (T, 33, 3) raw landmarks
Đầu ra  : (T, D) feature vector (Joint Angles + Limb Vectors)
"""
import numpy as np
from config import ONE_EURO_MINCUTOFF, ONE_EURO_BETA, ONE_EURO_DCUTOFF


# ─── One Euro Filter ─────────────────────────────────────────────────────────

class _LowPassFilter:
    def __init__(self):
        self.y = self.a = None

    def set_alpha(self, alpha):
        self.a = alpha

    def filter(self, value, alpha=None):
        if alpha is not None:
            self.a = alpha
        if self.y is None:
            self.y = value
        else:
            self.y = self.a * value + (1 - self.a) * self.y
        return self.y

    def last_value(self):
        return self.y


class OneEuroFilter:
    def __init__(self, freq=30.0, mincutoff=ONE_EURO_MINCUTOFF,
                 beta=ONE_EURO_BETA, dcutoff=ONE_EURO_DCUTOFF):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x = _LowPassFilter()
        self.dx = _LowPassFilter()
        self.lasttime = None

    @staticmethod
    def _alpha(cutoff, freq):
        te = 1.0 / freq
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, value):
        # derivative
        prev = self.x.last_value()
        if prev is None:
            dx = 0.0
        else:
            dx = (value - prev) * self.freq
        edx = self.dx.filter(dx, alpha=self._alpha(self.dcutoff, self.freq))
        cutoff = self.mincutoff + self.beta * abs(edx)
        return self.x.filter(value, alpha=self._alpha(cutoff, self.freq))


def apply_one_euro_filter(landmarks: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """
    landmarks: (T, 33, 3)
    returns  : (T, 33, 3) smoothed
    """
    T, N, D = landmarks.shape
    smoothed = np.zeros_like(landmarks)
    # Tạo filter riêng cho mỗi keypoint × mỗi chiều
    filters = [[OneEuroFilter(freq=fps) for _ in range(D)] for _ in range(N)]
    for t in range(T):
        for n in range(N):
            for d in range(D):
                smoothed[t, n, d] = filters[n][d].filter(landmarks[t, n, d])
    return smoothed


# ─── Feature Extraction ───────────────────────────────────────────────────────

# (joint_a, vertex, joint_b) — các bộ ba để tính góc
ANGLE_TRIPLETS = [
    # Tay
    (11, 13, 15),  # vai trái – khuỷu trái – cổ tay trái
    (12, 14, 16),  # vai phải – khuỷu phải – cổ tay phải
    (13, 11, 23),  # khuỷu trái – vai trái – hông trái
    (14, 12, 24),
    # Chân
    (11, 23, 25),  # vai trái – hông trái – gối trái
    (12, 24, 26),
    (23, 25, 27),  # hông trái – gối trái – mắt cá trái
    (24, 26, 28),
    # Thân
    (11, 12, 24),  # vai trái – vai phải – hông phải
    (23, 24, 12),
]

# (a, b) — các đoạn xương để lấy vector đơn vị
LIMB_PAIRS = [
    (11, 13), (13, 15),   # cánh tay trái, cẳng tay trái
    (12, 14), (14, 16),
    (11, 23), (12, 24),   # thân
    (23, 25), (25, 27),   # đùi trái, cẳng chân trái
    (24, 26), (26, 28),
]


def _angle(a, b, c):
    """Góc tại b giữa ba điểm a-b-c (radians)."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """
    landmarks: (T, 33, 3)
    returns  : (T, D) — D = len(ANGLE_TRIPLETS) + len(LIMB_PAIRS)*3
    """
    T = landmarks.shape[0]
    n_angles = len(ANGLE_TRIPLETS)
    n_limbs  = len(LIMB_PAIRS)
    feat_dim = n_angles + n_limbs * 3
    features = np.zeros((T, feat_dim), dtype=np.float32)

    for t in range(T):
        lm = landmarks[t]  # (33, 3)
        row = []
        # Joint angles
        for (a, b, c) in ANGLE_TRIPLETS:
            row.append(_angle(lm[a], lm[b], lm[c]))
        # Limb unit vectors
        for (a, b) in LIMB_PAIRS:
            vec = lm[b] - lm[a]
            norm = np.linalg.norm(vec) + 1e-8
            row.extend((vec / norm).tolist())
        features[t] = row

    return features  # (T, D)


def preprocess(landmarks: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Full preprocessing: filter → feature extraction."""
    smoothed = apply_one_euro_filter(landmarks, fps)
    return extract_features(smoothed)
