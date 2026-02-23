"""
UploadPage — Trang 1: Chọn video + preview + chạy pipeline.
Tính năng mới:
  - Library panel: chọn bài tập Expert từ thư viện
  - Đăng ký bài tập vào thư viện (dialog nhập tên)
  - Auto-cache ngay khi upload video (background)
  - Nút Tập trực tiếp
"""
import os
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QProgressBar, QFileDialog, QFrame, QSizePolicy,
    QInputDialog, QMessageBox,
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont

from ui.widgets.video_player import VideoPlayerWidget
from config import JOINT_CHOICES
from utils.exercise_db import get_db


class UploadPage(QWidget):
    analyze_requested = pyqtSignal(str, str, object, object, object)
    # expert_path, user_path, joint_triplet, preloaded_expert_lm, preloaded_user_lm
    live_requested    = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._expert_path = None
        self._user_path   = None
        self._expert_lm   = None   # preloaded (từ library hoặc async cache)
        self._user_lm     = None   # preloaded (từ async cache)
        self._setup_ui()
        self._refresh_library()

    # ── UI Setup ──────────────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(16)

        # Header
        hdr = QLabel("PoseCompare — Phân tích Động tác")
        hdr.setObjectName("pageTitle")
        hdr.setAlignment(Qt.AlignCenter)
        root.addWidget(hdr)

        sub = QLabel("Tải lên video Chuyên gia và Người dùng để bắt đầu phân tích")
        sub.setObjectName("pageSubtitle")
        sub.setAlignment(Qt.AlignCenter)
        root.addWidget(sub)

        root.addSpacing(8)

        # Video upload row
        video_row = QHBoxLayout()
        video_row.setSpacing(24)
        video_row.addLayout(self._build_expert_panel())
        video_row.addLayout(self._build_user_panel())
        root.addLayout(video_row)

        root.addSpacing(8)

        # Joint selector
        opt_row = QHBoxLayout()
        opt_row.setSpacing(12)
        lbl_joint = QLabel("Khớp phân tích:")
        lbl_joint.setObjectName("optLabel")
        self.combo_joint = QComboBox()
        self.combo_joint.setObjectName("jointCombo")
        self.combo_joint.setMinimumWidth(220)
        for name in JOINT_CHOICES:
            self.combo_joint.addItem(name)
        opt_row.addStretch()
        opt_row.addWidget(lbl_joint)
        opt_row.addWidget(self.combo_joint)
        opt_row.addStretch()
        root.addLayout(opt_row)

        # Button row
        btn_row = QHBoxLayout()

        self.btn_live = QPushButton("Tập trực tiếp")
        self.btn_live.setObjectName("btnBack")
        self.btn_live.setFixedHeight(44)
        self.btn_live.setMinimumWidth(160)
        self.btn_live.clicked.connect(self.live_requested)

        self.btn_analyze = QPushButton("Bắt đầu Phân tích")
        self.btn_analyze.setObjectName("btnAnalyze")
        self.btn_analyze.setFixedHeight(44)
        self.btn_analyze.setMinimumWidth(220)
        self.btn_analyze.clicked.connect(self._on_analyze)

        btn_row.addStretch()
        btn_row.addWidget(self.btn_live)
        btn_row.addSpacing(12)
        btn_row.addWidget(self.btn_analyze)
        btn_row.addStretch()
        root.addLayout(btn_row)

        # Progress
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("statusLabel")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setVisible(False)
        root.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("mainProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        root.addStretch()

    # ── Expert Panel (with library) ───────────────────────────────────────────
    def _build_expert_panel(self) -> QVBoxLayout:
        col = QVBoxLayout()
        card = QFrame()
        card.setObjectName("videoCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 12, 12, 12)
        cl.setSpacing(8)

        lbl = QLabel("Video Chuyên Gia (Expert)")
        lbl.setObjectName("videoTitle")
        lbl.setAlignment(Qt.AlignCenter)
        cl.addWidget(lbl)

        self._expert_player = VideoPlayerWidget(label="")
        self._expert_player.setMinimumHeight(240)
        cl.addWidget(self._expert_player)

        btn_pick = QPushButton("Chọn Video...")
        btn_pick.setObjectName("btnUpload")
        btn_pick.setFixedHeight(36)
        btn_pick.clicked.connect(lambda: self._pick_file("expert"))
        cl.addWidget(btn_pick)

        # ── Library section ──────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#E5E7EB;")
        cl.addWidget(sep)

        lib_lbl = QLabel("Thư viện bài tập")
        lib_lbl.setObjectName("optLabel")
        lib_lbl.setAlignment(Qt.AlignCenter)
        cl.addWidget(lib_lbl)

        lib_row = QHBoxLayout()
        self._lib_combo = QComboBox()
        self._lib_combo.setObjectName("jointCombo")
        self._lib_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._lib_combo.setFixedHeight(32)

        self._btn_lib_pick = QPushButton("Chọn")
        self._btn_lib_pick.setObjectName("btnUpload")
        self._btn_lib_pick.setFixedSize(64, 32)
        self._btn_lib_pick.clicked.connect(self._on_lib_pick)

        lib_row.addWidget(self._lib_combo)
        lib_row.addWidget(self._btn_lib_pick)
        cl.addLayout(lib_row)

        self._btn_register = QPushButton("Đăng ký bài này vào thư viện...")
        self._btn_register.setObjectName("btnUpload")
        self._btn_register.setFixedHeight(32)
        self._btn_register.setEnabled(False)
        self._btn_register.clicked.connect(self._on_register)
        cl.addWidget(self._btn_register)

        col.addWidget(card)
        return col

    # ── User Panel ────────────────────────────────────────────────────────────
    def _build_user_panel(self) -> QVBoxLayout:
        col = QVBoxLayout()
        card = QFrame()
        card.setObjectName("videoCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 12, 12, 12)
        cl.setSpacing(8)

        lbl = QLabel("Video Người Dùng (User)")
        lbl.setObjectName("videoTitle")
        lbl.setAlignment(Qt.AlignCenter)
        cl.addWidget(lbl)

        self._user_player = VideoPlayerWidget(label="")
        self._user_player.setMinimumHeight(240)
        cl.addWidget(self._user_player)

        btn_pick = QPushButton("Chọn Video...")
        btn_pick.setObjectName("btnUpload")
        btn_pick.setFixedHeight(36)
        btn_pick.clicked.connect(lambda: self._pick_file("user"))
        cl.addWidget(btn_pick)

        col.addWidget(card)
        return col

    # ── Library helpers ───────────────────────────────────────────────────────
    def _refresh_library(self):
        self._lib_combo.clear()
        names = get_db().list_names()
        if names:
            for n in names:
                self._lib_combo.addItem(n)
            self._btn_lib_pick.setEnabled(True)
        else:
            self._lib_combo.addItem("(Chưa có bài tập)")
            self._btn_lib_pick.setEnabled(False)

    def _on_lib_pick(self):
        name = self._lib_combo.currentText()
        lm   = get_db().get_landmarks(name)
        if lm is None:
            QMessageBox.warning(self, "Thư viện", f"Không tìm thấy cache cho '{name}'.")
            return
        vp = get_db().get_video_path(name)
        self._expert_lm   = lm
        self._expert_path = vp or ""
        if vp and os.path.exists(vp):
            self._expert_player.load(vp)
        self.lbl_status.setText(f"Expert: '{name}' từ thư viện (cache sẵn).")
        self.lbl_status.setVisible(True)

    def _on_register(self):
        if not self._expert_path:
            return
        name, ok = QInputDialog.getText(
            self, "Đăng ký bài tập",
            "Nhập tên bài tập (vd: Squat, Deadlift...):"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if self._expert_lm is None:
            QMessageBox.information(
                self, "Đang xử lý",
                "Video đang được trích xuất. Vui lòng đợi và thử lại."
            )
            return
        get_db().register(name, self._expert_path, self._expert_lm)
        self._refresh_library()
        QMessageBox.information(self, "Đã đăng ký", f"Bài tập '{name}' đã lưu vào thư viện!")

    # ── File picker ───────────────────────────────────────────────────────────
    def _pick_file(self, key: str):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn video", "",
            "Video files (*.mp4 *.avi *.mov *.mkv *.wmv);;All files (*)"
        )
        if not path:
            return

        if key == "expert":
            self._expert_path = path
            self._expert_lm   = None   # reset preloaded
            self._btn_register.setEnabled(False)
            self._expert_player.load(path)
            # Auto-cache ngầm
            self._start_async_cache(path, "expert")
        else:
            self._user_path = path
            self._user_lm   = None
            self._user_player.load(path)
            self._start_async_cache(path, "user")

    def _start_async_cache(self, path: str, key: str):
        """Chạy extraction ngầm ngay khi upload để cache landmarks."""
        from pipeline.pose_estimation import extract_async
        self.lbl_status.setText(f"Đang cache {key} video ngầm...")
        self.lbl_status.setVisible(True)

        def _done(lm):
            if lm is None:
                return
            if key == "expert":
                self._expert_lm = lm
                self._btn_register.setEnabled(True)
                self.lbl_status.setText("Cache Expert xong — sẵn sàng phân tích.")
            else:
                self._user_lm = lm
                self.lbl_status.setText("Cache User xong — sẵn sàng phân tích.")

        extract_async(path, on_done=_done)

    # ── Analyze ───────────────────────────────────────────────────────────────
    def _on_analyze(self):
        if not self._expert_path or not self._user_path:
            self.lbl_status.setText("Vui lòng chọn đủ hai video trước khi phân tích.")
            self.lbl_status.setVisible(True)
            return

        joint_name    = self.combo_joint.currentText()
        joint_triplet = JOINT_CHOICES.get(joint_name)

        self.btn_analyze.setEnabled(False)
        self.lbl_status.setText("Đang khởi động pipeline...")
        self.lbl_status.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)

        self.analyze_requested.emit(
            self._expert_path,
            self._user_path,
            joint_triplet,
            self._expert_lm,   # có thể None nếu cache chưa xong
            self._user_lm,
        )

    # ── Public slots ──────────────────────────────────────────────────────────
    def update_progress(self, percent: int, message: str):
        self.progress_bar.setValue(percent)
        self.lbl_status.setText(message)

    def reset(self):
        self._expert_path = None
        self._user_path   = None
        self._expert_lm   = None
        self._user_lm     = None
        self.btn_analyze.setEnabled(True)
        self._btn_register.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.lbl_status.setVisible(False)
        self._expert_player.stop()
        self._user_player.stop()
        self._refresh_library()
