import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
CHART_DIR  = os.path.join(BASE_DIR, "charts")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHART_DIR,  exist_ok=True)

# ─── MediaPipe ───────────────────────────────────────────────────────────────
MP_MODEL_COMPLEXITY = 1          # 0=lite, 1=full, 2=heavy
MP_MIN_DETECTION_CONFIDENCE = 0.5
MP_MIN_TRACKING_CONFIDENCE  = 0.5

# ─── One Euro Filter ─────────────────────────────────────────────────────────
ONE_EURO_MINCUTOFF = 1.0
ONE_EURO_BETA      = 0.0
ONE_EURO_DCUTOFF   = 1.0

# ─── CTW ─────────────────────────────────────────────────────────────────────
CTW_N_ITER          = 10   # 20→10: convergence đạt ở iter 5-8, tiết kiệm ~50% CTW time
CTW_N_COMPONENTS    = 8   # CCA dimensions

# ─── Scoring ─────────────────────────────────────────────────────────────────
SCORE_SIGMA         = 0.3   # Gaussian sigma for distance→score
TOP_K_ERRORS        = 5

# ─── Joints ──────────────────────────────────────────────────────────────────
JOINT_CHOICES = {
    "Tất cả (All)":         None,
    "Khuỷu tay trái":       (11, 13, 15),
    "Khuỷu tay phải":       (12, 14, 16),
    "Vai trái":             (13, 11, 23),
    "Vai phải":             (14, 12, 24),
    "Hông trái":            (11, 23, 25),
    "Hông phải":            (12, 24, 26),
    "Đầu gối trái":         (23, 25, 27),
    "Đầu gối phải":         (24, 26, 28),
}

# ─── UI ──────────────────────────────────────────────────────────────────────
APP_TITLE   = "PoseCompare — Phân tích Động tác"
WIN_WIDTH   = 1280
WIN_HEIGHT  = 800
