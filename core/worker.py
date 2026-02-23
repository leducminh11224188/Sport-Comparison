"""
QThread Worker — chạy toàn bộ pipeline trong background thread.
Signals:
    progress(int percent, str message)
    finished(dict results)
    error(str message)
"""
from PyQt5.QtCore import QThread, pyqtSignal
import traceback
import time
import numpy as np


class PipelineWorker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, expert_path: str, user_path: str,
                 joint_triplet=None,
                 preloaded_expert_lm: np.ndarray = None,
                 preloaded_user_lm:   np.ndarray = None):
        super().__init__()
        self.expert_path          = expert_path
        self.user_path            = user_path
        self.joint_triplet        = joint_triplet
        self.preloaded_expert_lm  = preloaded_expert_lm
        self.preloaded_user_lm    = preloaded_user_lm

    def run(self):
        try:
            from pipeline.pose_estimation import extract_landmarks_parallel, extract_landmarks
            from pipeline.preprocessing   import preprocess, apply_one_euro_filter
            from pipeline.ctw             import ctw_align
            from pipeline.scoring         import compute_scores, detect_peak_errors, build_deviation_table
            from utils.chart_helpers      import (plot_distances, plot_trajectory,
                                                   plot_joint_angles, plot_convergence,
                                                   plot_3d_trajectory)

            t_total = time.perf_counter()

            # ── 1. Extract landmarks ──────────────────────────────────── 0→30%
            self.progress.emit(2, "Đang trích xuất pose...")
            t0 = time.perf_counter()

            have_expert = self.preloaded_expert_lm is not None
            have_user   = self.preloaded_user_lm   is not None

            if have_expert and have_user:
                # Cả hai đã cache → bỏ qua extraction hoàn toàn
                landmarks_expert = self.preloaded_expert_lm
                landmarks_user   = self.preloaded_user_lm
                self.progress.emit(30, "Dùng cache — trích xuất pose tức thì.")
            elif have_expert:
                # Chỉ user cần extract
                self.progress.emit(2, "Expert từ cache, đang trích xuất User...")
                landmarks_user   = extract_landmarks(self.user_path)
                landmarks_expert = self.preloaded_expert_lm
                self.progress.emit(30, "Trích xuất User hoàn tất.")
            elif have_user:
                # Chỉ expert cần extract
                self.progress.emit(2, "User từ cache, đang trích xuất Expert...")
                landmarks_expert = extract_landmarks(self.expert_path)
                landmarks_user   = self.preloaded_user_lm
                self.progress.emit(30, "Trích xuất Expert hoàn tất.")
            else:
                # Cả hai cần extract song song
                landmarks_expert, landmarks_user = extract_landmarks_parallel(
                    self.expert_path, self.user_path
                )
                self.progress.emit(30, "Trích xuất pose hoàn tất.")

            print(f"[⏱] Pose extraction : {time.perf_counter() - t0:.2f}s")

            # ── 2. Filter + Feature extraction ───────────────────────── 30→50%
            self.progress.emit(32, "Đang lọc nhiễu & trích đặc trưng...")
            t1 = time.perf_counter()
            feat_expert = preprocess(landmarks_expert)
            self.progress.emit(40, "Đặc trưng Expert xong.")
            feat_user   = preprocess(landmarks_user)
            self.progress.emit(50, "Đặc trưng User xong.")
            print(f"[⏱] Preprocessing   : {time.perf_counter() - t1:.2f}s")

            # ── 2b. Mismatch detection ────────────────────────────────── (fast)
            from pipeline.scoring import detect_exercise_mismatch
            mismatch = detect_exercise_mismatch(feat_expert, feat_user)
            if mismatch["is_mismatch"]:
                self.progress.emit(100, "Phát hiện không khớp bài tập.")
                self.finished.emit({
                    "mismatch":        mismatch,
                    "scores":          {"overall": 0, "upper_body": 0, "lower_body": 0,
                                        "distances": None, "per_frame_diffs": None},
                    "peak_errors":     [],
                    "deviation_table": [],
                    "charts":          {},
                    "expert_path":     self.expert_path,
                    "user_path":       self.user_path,
                    "ctw_convergence": [],
                })
                return

            # ── 3. CTW Alignment ──────────────────────────────────────── 50→75%
            self.progress.emit(52, "Đang căn chỉnh thời gian (CTW)...")
            t2 = time.perf_counter()
            ctw_result = ctw_align(feat_expert, feat_user)
            aligned_X  = ctw_result["aligned_X"]
            aligned_Y  = ctw_result["aligned_Y"]
            self.progress.emit(75, "CTW căn chỉnh xong.")
            print(f"[⏱] CTW alignment   : {time.perf_counter() - t2:.2f}s")


            # ── 4. Scoring ────────────────────────────────────────────── 75→90%
            self.progress.emit(77, "Đang tính điểm & phân tích lỗi...")
            t3 = time.perf_counter()
            scores_dict = compute_scores(aligned_X, aligned_Y)
            distances   = scores_dict["distances"]
            peak_errors = detect_peak_errors(distances)

            angle_names = [
                "Khuỷu T", "Khuỷu P", "Vai T", "Vai P",
                "Hông T", "Hông P", "Gối T", "Gối P",
                "Thân T", "Thân P",
            ]
            deviation_table = build_deviation_table(aligned_X, aligned_Y, angle_names)
            self.progress.emit(88, "Đang tạo biểu đồ...")
            print(f"[⏱] Scoring         : {time.perf_counter() - t3:.2f}s")

            # ── 5. Charts ─────────────────────────────────────────────── 88→100%
            t4 = time.perf_counter()
            smooth_expert = apply_one_euro_filter(landmarks_expert)
            smooth_user   = apply_one_euro_filter(landmarks_user)

            charts = {
                "distances":    plot_distances(distances),
                "trajectory":   plot_trajectory(aligned_X, aligned_Y),
                "joint_angles": plot_joint_angles(aligned_X, aligned_Y),
                "convergence":  plot_convergence(ctw_result["convergence"]),
                "3d_expert":    plot_3d_trajectory(smooth_expert, "3D Trajectory — Expert"),
                "3d_user":      plot_3d_trajectory(smooth_user,   "3D Trajectory — User"),
            }
            self.progress.emit(100, "Hoàn tất!")
            print(f"[⏱] Chart rendering : {time.perf_counter() - t4:.2f}s")
            print(f"[⏱] ─────────────────────────────────")
            print(f"[⏱] TOTAL pipeline  : {time.perf_counter() - t_total:.2f}s")
            print(f"[⏱] ─────────────────────────────────")

            # ── Trả kết quả ───────────────────────────────────────────────────
            results = {
                "scores":          scores_dict,
                "peak_errors":     peak_errors,
                "deviation_table": deviation_table,
                "charts":          charts,
                "expert_path":     self.expert_path,
                "user_path":       self.user_path,
                "ctw_convergence": ctw_result["convergence"],
            }
            self.finished.emit(results)

        except Exception:
            self.error.emit(traceback.format_exc())
