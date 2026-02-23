"""
LiveScorer — Tính điểm pose real-time cho tập luyện trực tiếp.

Thuật toán:
  1. Lấy frame webcam hiện tại → trích xuất features (angles + limbs)
  2. So sánh với toàn bộ frames của expert (nearest-neighbor bằng cosine/L2)
  3. Tính score 0-100 từ khoảng cách tốt nhất
  4. Trả về: score + index frame expert gần nhất + per-joint feedback

Không dùng CTW/DTW → đủ nhanh cho real-time (~30fps).
"""
import numpy as np
from pipeline.preprocessing import extract_features, apply_one_euro_filter, ANGLE_TRIPLETS


# Tên các góc khớp (hiển thị feedback cho người dùng)
JOINT_NAMES = [
    "Khuỷu Trái", "Khuỷu Phải",
    "Vai Trái",   "Vai Phải",
    "Hông Trái",  "Hông Phải",
    "Gối Trái",   "Gối Phải",
    "Thân Trái",  "Thân Phải",
]


class LiveScorer:
    """
    Khởi tạo một lần với expert landmarks, gọi score_frame() mỗi frame webcam.
    """

    def __init__(self, expert_landmarks: np.ndarray):
        """
        expert_landmarks: (T, 33, 3) — từ ExerciseDB hoặc pose_estimation
        """
        # Trích xuất features cho toàn bộ expert một lần (không lặp lại)
        smoothed      = apply_one_euro_filter(expert_landmarks)
        self._expert_feat = extract_features(smoothed)  # (T, D)
        self._T = self._expert_feat.shape[0]

        # Chuẩn hóa để cosine similarity nhanh hơn
        norms = np.linalg.norm(self._expert_feat, axis=1, keepdims=True) + 1e-8
        self._expert_norm = self._expert_feat / norms   # (T, D)

    def score_frame(self, frame_landmarks: np.ndarray) -> dict:
        """
        frame_landmarks: (33, 3) — landmarks của 1 frame webcam

        Trả về:
            score        : float 0-100
            expert_frame : int — index frame expert gần nhất
            joint_errors : list[float] — sai lệch (°) cho từng khớp
            joint_names  : list[str]
            feedback     : str — chuỗi mô tả ngắn
        """
        # Feature của frame hiện tại
        feat = self._frame_features(frame_landmarks)   # (D,)
        if feat is None:
            return self._empty_result()

        # Nearest-neighbor trong không gian feature (L2)
        diffs      = self._expert_feat - feat[np.newaxis, :]  # (T, D)
        distances  = np.linalg.norm(diffs, axis=1)            # (T,)
        best_idx   = int(np.argmin(distances))
        best_dist  = float(distances[best_idx])

        # Score: Gaussian decay (sigma=0.3 rad)
        n_angles = len(ANGLE_TRIPLETS)
        angle_dists = np.abs(self._expert_feat[best_idx, :n_angles] - feat[:n_angles])
        angle_mae   = float(np.mean(angle_dists))
        score = round(np.exp(-0.5 * (angle_mae / 0.3) ** 2) * 100, 1)

        # Per-joint error (degrees)
        joint_errors = [round(np.degrees(float(d)), 1)
                        for d in angle_dists[:len(JOINT_NAMES)]]

        # Feedback tự động
        feedback = self._make_feedback(joint_errors)

        return {
            "score":        score,
            "expert_frame": best_idx,
            "joint_errors": joint_errors,
            "joint_names":  JOINT_NAMES,
            "feedback":     feedback,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _frame_features(lm: np.ndarray):
        """(33,3) → feature vector (D,). Trả về None nếu lm toàn 0."""
        if np.all(lm == 0):
            return None
        # Wrap thành (1,33,3) để dùng lại extract_features
        feat = extract_features(lm[np.newaxis, :, :])  # (1,D)
        return feat[0]

    @staticmethod
    def _make_feedback(joint_errors: list) -> str:
        worst_idx   = int(np.argmax(joint_errors))
        worst_deg   = joint_errors[worst_idx]
        worst_name  = JOINT_NAMES[worst_idx] if worst_idx < len(JOINT_NAMES) else "?"
        if worst_deg < 5:
            return "Tuyệt vời! Giữ nguyên tư thế."
        elif worst_deg < 15:
            return f"Khá tốt. Điều chỉnh {worst_name} thêm một chút."
        else:
            return f"Chú ý {worst_name} — lệch {worst_deg:.0f}°"

    @staticmethod
    def _empty_result() -> dict:
        return {
            "score":        0.0,
            "expert_frame": 0,
            "joint_errors": [0.0] * len(JOINT_NAMES),
            "joint_names":  JOINT_NAMES,
            "feedback":     "Không phát hiện được pose.",
        }
