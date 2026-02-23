"""
GĐ4: Scoring & Error Detection
Đầu vào : aligned_X, aligned_Y từ CTW
Đầu ra  : scores dict + deviation table + top error frames
"""
import numpy as np
from config import SCORE_SIGMA, TOP_K_ERRORS

# MediaPipe landmark groups
UPPER_INDICES = list(range(11, 23))   # vai → cổ tay
LOWER_INDICES = list(range(23, 33))   # hông → bàn chân

# ─── Feature dimensions tương ứng với preprocessing.py ───────────────────────
# 10 góc + 10 limb * 3 = 40 dims tổng
N_ANGLES = 10
N_LIMBS  = 10
ANGLE_DIM = N_ANGLES           # features[0:10]
LIMB_DIM  = N_LIMBS * 3       # features[10:40]

def detect_exercise_mismatch(feat_expert: np.ndarray,
                              feat_user: np.ndarray) -> dict:
    """
    Phát hiện bài tập không khớp bằng Spearman Rank Correlation
    của "Activity Profile" (biên độ dao động từng khớp).

    Nguyên lý:
      - Mỗi bài tập có "dấu vân tay" riêng: khớp nào cử động nhiều → std cao.
        Squat:   Gối > Hông > Thân > Vai > Khuỷu
        Push-up: Khuỷu > Vai > Thân > Hông > Gối
      - Spearman rank correlation so sánh THỨ HẠNG, không quan tâm giá trị tuyệt đối
        → robust với người to/nhỏ, nhanh/chậm khác nhau.
      - Cùng bài → rank tương tự → ρ ≈ +0.7 ~ +1.0
      - Khác bài → rank lật ngược → ρ ≈ -1.0 ~ +0.3

    Không dùng cosine similarity.
    """
    from scipy.stats import spearmanr

    N = N_ANGLES

    # Biên độ dao động (std) từng góc khớp → "activity profile"
    std_ex = np.std(feat_expert[:, :N], axis=0)
    std_us = np.std(feat_user[:, :N],   axis=0)

    # Spearman rank correlation
    rho, _ = spearmanr(std_ex, std_us)
    rho = float(rho) if not np.isnan(rho) else 0.0

    # Chuyển rho (-1 ~ +1) thành sim_pct (0 ~ 100)
    sim_pct = round((rho + 1) / 2 * 100, 1)   # -1→0%, 0→50%, +1→100%

    print(f"[Mismatch] spearman_rho={rho:.3f}  similarity={sim_pct}%")

    if rho < 0.30:
        return {
            "is_mismatch": True,
            "similarity":  sim_pct,
            "level":       "wrong_exercise",
            "explanation": (
                f"Hai bài tập khác hẳn nhau (tương đồng chuyển động: {sim_pct}%). "
                "Các nhóm khớp cử động chính của người dùng hoàn toàn khác "
                "với chuyên gia. Vui lòng chọn đúng bài tập mẫu."
            ),
        }
    elif rho < 0.55:
        return {
            "is_mismatch": True,
            "similarity":  sim_pct,
            "level":       "poor_form",
            "explanation": (
                f"Động tác sai hoàn toàn (tương đồng chuyển động: {sim_pct}%). "
                "Người dùng có thể đang tập đúng bài nhưng sai hướng hoặc "
                "sai biên độ nghiêm trọng. Hãy xem lại hướng dẫn cơ bản."
            ),
        }
    else:
        return {
            "is_mismatch": False,
            "similarity":  sim_pct,
            "level":       "ok",
            "explanation": "",
        }



def _mae_to_score(mae: float, sigma: float = SCORE_SIGMA) -> float:
    """
    Chuyển Mean Absolute Error per-dim → score 0-100.
    mae  : trung bình |expert - user| theo từng chiều đặc trưng (radian scale ~0–π)
    sigma: ngưỡng "chấp nhận được" — mặc định 0.3 rad ≈ 17° là hợp lý
    """
    score = np.exp(-0.5 * (mae / sigma) ** 2) * 100
    return round(float(score), 1)


def compute_scores(aligned_X: np.ndarray, aligned_Y: np.ndarray) -> dict:
    """
    Tính Overall / Upper Body / Lower Body score.
    aligned_X, aligned_Y : (L, D)

    Dùng Mean Absolute Error per-dimension để tránh L2 norm bị "phồng" theo số chiều.
    """
    diffs = np.abs(aligned_X - aligned_Y)   # (L, D)

    # Overall — chỉ dùng phần góc (index 0:N_ANGLES) vì limb vectors scale khác
    angle_diffs = diffs[:, :N_ANGLES]                    # (L, 10)
    overall_mae = float(np.mean(angle_diffs))            # scalar: trung bình toàn bộ

    # Upper / lower — chia đôi 10 góc
    upper_mae = float(np.mean(diffs[:, :N_ANGLES // 2]))
    lower_mae = float(np.mean(diffs[:, N_ANGLES // 2:N_ANGLES]))

    # Per-frame distance dùng để vẽ chart & detect errors (L2 của angles)
    distances = np.linalg.norm(angle_diffs, axis=1)     # (L,)

    return {
        "overall":    _mae_to_score(overall_mae),
        "upper_body": _mae_to_score(upper_mae),
        "lower_body": _mae_to_score(lower_mae),
        "distances":  distances,
        "per_frame_diffs": diffs,
    }


def detect_peak_errors(distances: np.ndarray, k: int = TOP_K_ERRORS) -> list:
    """
    Trả về top-k dict [{frame, distance, severity}]
    """
    top_idx = np.argsort(distances)[::-1][:k]
    results = []
    max_d = distances.max() + 1e-8
    for idx in top_idx:
        d = float(distances[idx])
        ratio = d / max_d
        if ratio > 0.75:
            severity = "Cao"
        elif ratio > 0.4:
            severity = "Trung bình"
        else:
            severity = "Thấp"
        results.append({"frame": int(idx), "distance": round(d, 4), "severity": severity})
    return results


def build_deviation_table(aligned_X: np.ndarray,
                           aligned_Y: np.ndarray,
                           angle_names: list = None) -> list:
    """
    Tạo bảng lệch góc trung bình cho mỗi joint angle.
    Trả về list of dict: {joint, expert_deg, user_deg, delta_deg, status}
    """
    from pipeline.preprocessing import ANGLE_TRIPLETS
    if angle_names is None:
        angle_names = [f"Góc {i+1}" for i in range(N_ANGLES)]

    rows = []
    for i, name in enumerate(angle_names):
        if i >= aligned_X.shape[1]:
            break
        ex_rad = float(np.mean(aligned_X[:, i]))
        us_rad = float(np.mean(aligned_Y[:, i]))
        ex_deg = round(np.degrees(ex_rad), 1)
        us_deg = round(np.degrees(us_rad), 1)
        delta  = round(abs(ex_deg - us_deg), 1)
        if delta < 5:
            status = "Tốt"
        elif delta < 15:
            status = "Khá"
        else:
            status = "Lệch"
        rows.append({
            "joint":      name,
            "expert_deg": ex_deg,
            "user_deg":   us_deg,
            "delta_deg":  delta,
            "status":     status,
        })
    return rows
