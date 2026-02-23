"""
LiveTrainingPage — Trang tập luyện trực tiếp qua webcam.
- Chọn bài tập từ thư viện
- Webcam real-time pose estimation
- Score + feedback cập nhật mỗi frame
- Hiển thị video expert bên cạnh (sync theo frame gần nhất)
"""
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QSizePolicy, QProgressBar, QSplitter,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor

from utils.exercise_db import get_db
from pipeline.live_scorer import LiveScorer
from pipeline.pose_estimation import _get_model_path


# ─── Worker thread: webcam capture + MediaPipe ────────────────────────────────

class _WebcamWorker(QThread):
    """Chạy trong background: đọc webcam → pose → emit landmarks + frame."""
    frame_ready = pyqtSignal(np.ndarray, np.ndarray)  # (bgr_frame, landmarks (33,3))
    error       = pyqtSignal(str)

    def __init__(self, cam_index: int = 0):
        super().__init__()
        self._cam_index  = cam_index
        self._running    = False
        self._model_path = None

    def start_capture(self, model_path: str):
        self._model_path = model_path
        self._running    = True
        self.start()

    def stop_capture(self):
        self._running = False
        self.wait(3000)

    def run(self):
        BaseOptions    = mp_python.BaseOptions
        PoseLandmarker = mp_vision.PoseLandmarker
        LandmarkerOpts = mp_vision.PoseLandmarkerOptions
        RunningMode    = mp_vision.RunningMode

        options = LandmarkerOpts(
            base_options=BaseOptions(model_asset_path=self._model_path),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )

        cap = cv2.VideoCapture(self._cam_index)
        if not cap.isOpened():
            self.error.emit("Không mở được webcam.")
            return

        fps        = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx  = 0

        with PoseLandmarker.create_from_options(options) as landmarker:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms    = int(frame_idx * 1000 / fps)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result   = landmarker.detect_for_video(mp_image, ts_ms)

                if result.pose_world_landmarks:
                    lm     = result.pose_world_landmarks[0]
                    coords = np.array([[p.x, p.y, p.z] for p in lm],
                                      dtype=np.float32)

                    # Vẽ skeleton trên frame
                    self._draw_skeleton(frame, result)
                else:
                    coords = np.zeros((33, 3), dtype=np.float32)

                self.frame_ready.emit(frame.copy(), coords)
                frame_idx += 1

        cap.release()

    @staticmethod
    def _draw_skeleton(frame, result):
        """Vẽ landmark pose lên frame BGR."""
        if not result.pose_landmarks:
            return
        h, w = frame.shape[:2]
        CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
        lms = result.pose_landmarks[0]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], (0, 200, 100), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (0, 255, 180), -1)


# ─── Main Page ────────────────────────────────────────────────────────────────

class LiveTrainingPage(QWidget):
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scorer   = None
        self._worker   = None
        self._ex_lm    = None     # expert landmarks (T,33,3)
        self._ex_video = None     # path video expert (để preview)
        self._cap_ex   = None     # cv2.VideoCapture cho expert preview
        self._setup_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        btn_back = QPushButton("← Quay lại")
        btn_back.setObjectName("btnBack")
        btn_back.setFixedHeight(36)
        btn_back.clicked.connect(self._on_back)

        title = QLabel("Tập trực tiếp")
        title.setObjectName("pageTitle")
        title.setAlignment(Qt.AlignCenter)

        # Bộ chọn bài tập
        self._combo = QComboBox()
        self._combo.setObjectName("jointCombo")
        self._combo.setMinimumWidth(200)
        self._combo.setFixedHeight(36)

        self._btn_start = QPushButton("Bắt đầu")
        self._btn_start.setObjectName("btnAnalyze")
        self._btn_start.setFixedHeight(36)
        self._btn_start.clicked.connect(self._on_toggle)

        hdr.addWidget(btn_back)
        hdr.addStretch()
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._combo)
        hdr.addWidget(self._btn_start)
        root.addLayout(hdr)

        # Video row
        vid_row = QHBoxLayout()
        vid_row.setSpacing(16)

        # Expert preview
        ex_col = QVBoxLayout()
        ex_lbl = QLabel("Chuyên gia")
        ex_lbl.setObjectName("videoLabel")
        ex_lbl.setAlignment(Qt.AlignCenter)
        self._lbl_expert = QLabel()
        self._lbl_expert.setObjectName("vlcFrame")
        self._lbl_expert.setAlignment(Qt.AlignCenter)
        self._lbl_expert.setMinimumSize(480, 320)
        self._lbl_expert.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._lbl_expert.setStyleSheet("background:#111827; border-radius:8px;")
        self._lbl_expert.setText("Chọn bài tập để bắt đầu")
        ex_col.addWidget(ex_lbl)
        ex_col.addWidget(self._lbl_expert)
        vid_row.addLayout(ex_col)

        # Webcam
        cam_col = QVBoxLayout()
        cam_lbl = QLabel("Webcam của bạn")
        cam_lbl.setObjectName("videoLabel")
        cam_lbl.setAlignment(Qt.AlignCenter)
        self._lbl_cam = QLabel()
        self._lbl_cam.setObjectName("vlcFrame")
        self._lbl_cam.setAlignment(Qt.AlignCenter)
        self._lbl_cam.setMinimumSize(480, 320)
        self._lbl_cam.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._lbl_cam.setStyleSheet("background:#111827; border-radius:8px;")
        self._lbl_cam.setText("Webcam chưa bật")
        cam_col.addWidget(cam_lbl)
        cam_col.addWidget(self._lbl_cam)
        vid_row.addLayout(cam_col)

        root.addLayout(vid_row)

        # Score row
        score_row = QHBoxLayout()
        score_row.setSpacing(24)

        # Score circle (dùng QLabel)
        self._lbl_score = QLabel("—")
        self._lbl_score.setObjectName("kpiValue")
        self._lbl_score.setAlignment(Qt.AlignCenter)
        self._lbl_score.setFixedSize(100, 100)
        self._lbl_score.setStyleSheet(
            "font-size:38px; font-weight:700; color:#2563EB;"
            "background:#EFF6FF; border-radius:50px;"
        )
        score_row.addWidget(self._lbl_score)

        # Score bar + feedback
        fb_col = QVBoxLayout()
        self._score_bar = QProgressBar()
        self._score_bar.setObjectName("mainProgress")
        self._score_bar.setRange(0, 100)
        self._score_bar.setValue(0)
        self._score_bar.setFixedHeight(22)

        self._lbl_feedback = QLabel("Chọn bài tập và nhấn Bắt đầu")
        self._lbl_feedback.setObjectName("statusLabel")
        self._lbl_feedback.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._lbl_feedback.setWordWrap(True)
        fb_col.addWidget(self._score_bar)
        fb_col.addWidget(self._lbl_feedback)
        score_row.addLayout(fb_col)
        root.addLayout(score_row)

        # Timer cho expert preview frame
        self._ex_timer = QTimer(self)
        self._ex_timer.setInterval(33)   # ~30fps
        self._ex_timer.timeout.connect(self._advance_expert_frame)

    # ── Populate từ UploadPage ────────────────────────────────────────────────
    def refresh_library(self):
        """Gọi trước khi show trang để cập nhật danh sách bài tập."""
        self._combo.clear()
        names = get_db().list_names()
        if names:
            for n in names:
                self._combo.addItem(n)
            self._btn_start.setEnabled(True)
        else:
            self._combo.addItem("(Chưa có bài tập nào)")
            self._btn_start.setEnabled(False)

    # ── Controls ──────────────────────────────────────────────────────────────
    def _on_toggle(self):
        if self._worker and self._worker.isRunning():
            self._stop()
        else:
            self._start()

    def _start(self):
        name = self._combo.currentText()
        lm   = get_db().get_landmarks(name)
        if lm is None:
            self._lbl_feedback.setText("Không tìm thấy landmarks cho bài này.")
            return

        self._ex_lm    = lm
        self._scorer   = LiveScorer(lm)
        self._ex_video = get_db().get_video_path(name)

        # Mở video expert để sync preview
        if self._ex_video:
            if self._cap_ex:
                self._cap_ex.release()
            self._cap_ex = cv2.VideoCapture(self._ex_video)
            self._ex_timer.start()

        # Bắt đầu webcam worker
        self._worker = _WebcamWorker(cam_index=0)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.error.connect(self._on_cam_error)
        self._worker.start_capture(_get_model_path())

        self._btn_start.setText("Dừng")
        self._lbl_feedback.setText("Đang khởi động webcam...")

    def _stop(self):
        if self._worker:
            self._worker.stop_capture()
            self._worker = None
        self._ex_timer.stop()
        if self._cap_ex:
            self._cap_ex.release()
            self._cap_ex = None

        self._btn_start.setText("Bắt đầu")
        self._lbl_score.setText("—")
        self._score_bar.setValue(0)
        self._lbl_feedback.setText("Đã dừng.")
        self._lbl_cam.setText("Webcam chưa bật")
        self._lbl_cam.setStyleSheet("background:#111827; border-radius:8px;")

    def _on_back(self):
        self._stop()
        self.back_requested.emit()

    # ── Frame processing ──────────────────────────────────────────────────────
    def _on_frame(self, bgr: np.ndarray, landmarks: np.ndarray):
        # Hiển thị webcam frame
        self._show_frame(self._lbl_cam, bgr)

        if self._scorer is None:
            return

        result = self._scorer.score_frame(landmarks)
        score  = result["score"]

        # Cập nhật score
        self._lbl_score.setText(str(int(score)))
        self._score_bar.setValue(int(score))
        self._lbl_feedback.setText(result["feedback"])

        # Màu score bar theo mức
        if score >= 75:
            color = "#16A34A"   # xanh lá
        elif score >= 50:
            color = "#D97706"   # vàng
        else:
            color = "#DC2626"   # đỏ
        self._score_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background:{color}; border-radius:4px; }}"
        )

        # Sync expert video đến frame gần nhất
        if self._cap_ex and result["expert_frame"] is not None:
            self._cap_ex.set(cv2.CAP_PROP_POS_FRAMES, result["expert_frame"])

    def _advance_expert_frame(self):
        if not self._cap_ex:
            return
        ret, frame = self._cap_ex.read()
        if ret:
            self._show_frame(self._lbl_expert, frame)
        else:
            # Hết video → loop về đầu
            self._cap_ex.set(cv2.CAP_PROP_POS_FRAMES, 0)

    @staticmethod
    def _show_frame(label: QLabel, bgr: np.ndarray):
        """Chuyển BGR numpy → QPixmap hiển thị trong QLabel."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        label.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                label.width(), label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def _on_cam_error(self, msg: str):
        self._lbl_feedback.setText(f"Lỗi webcam: {msg}")
        self._btn_start.setText("Bắt đầu")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    def closeEvent(self, event):
        self._stop()
        super().closeEvent(event)
