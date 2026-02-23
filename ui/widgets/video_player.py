"""
VideoPlayerWidget — VLC backend (python-vlc).
VLC tự quản lý codec, không phụ thuộc DirectShow/WMP.
Yêu cầu: pip install python-vlc  +  VLC media player được cài trên máy.

Cách C: sau khi load video, đọc kích thước thực của video (video_get_size)
rồi điều chỉnh height của QFrame theo đúng aspect ratio → không còn viền đen.
"""
import vlc
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                              QPushButton, QSlider, QLabel, QSizePolicy, QFrame)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont


class _AspectFrame(QFrame):
    """QFrame tự giữ aspect ratio theo chiều rộng hiện tại."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._aspect = 16 / 9      # mặc định 16:9 trước khi biết thực tế
        self._aspect_known = False
        self.setObjectName("vlcFrame")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(180)

    def set_aspect(self, w: int, h: int):
        if w > 0 and h > 0:
            self._aspect = w / h
            self._aspect_known = True
            self.updateGeometry()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        if self._aspect_known:
            return max(int(width / self._aspect), 180)
        return max(width * 9 // 16, 180)


class VideoPlayerWidget(QWidget):
    def __init__(self, label: str = "Video", parent=None):
        super().__init__(parent)
        self._label_text = label
        self._duration_ms = 0

        # VLC instance
        self._instance = vlc.Instance("--no-xlib")
        self._player   = self._instance.media_player_new()

        self._setup_ui()

        # Timer để cập nhật slider & timestamp
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._update_ui)
        self._poll_timer.start()

        # Timer để đọc video size sau khi load (VLC cần vài frame mới có size)
        self._size_timer = QTimer(self)
        self._size_timer.setInterval(200)
        self._size_timer.timeout.connect(self._try_read_video_size)
        self._size_attempts = 0

    # ── UI ────────────────────────────────────────────────────────────────────
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Title
        if self._label_text:
            title = QLabel(self._label_text)
            title.setObjectName("videoLabel")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)

        # VLC render surface — aspect-ratio-aware
        self.video_frame = _AspectFrame()
        self.video_frame.setStyleSheet("background:#111827; border-radius:8px;")
        layout.addWidget(self.video_frame)

        # Seek slider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(0)
        self._slider_dragging = False
        self.slider.sliderPressed.connect(self._on_slider_press)
        self.slider.sliderReleased.connect(self._on_slider_release)
        self.slider.sliderMoved.connect(self._on_slider_moved)
        layout.addWidget(self.slider)

        # Controls
        ctrl = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("btnPlay")
        self.btn_play.setFixedHeight(32)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._toggle_play)

        self.lbl_time = QLabel("0:00 / 0:00")
        self.lbl_time.setObjectName("timeLabel")
        self.lbl_time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        ctrl.addWidget(self.btn_play)
        ctrl.addStretch()
        ctrl.addWidget(self.lbl_time)
        layout.addLayout(ctrl)

    def _attach_vlc_window(self):
        """Gắn VLC vào QFrame (phải gọi sau khi widget đã show)."""
        win_id = int(self.video_frame.winId())
        import sys
        if sys.platform == "win32":
            self._player.set_hwnd(win_id)
        elif sys.platform == "darwin":
            self._player.set_nsobject(win_id)
        else:
            self._player.set_xwindow(win_id)

    # ── Load ──────────────────────────────────────────────────────────────────
    def load(self, path: str):
        self.stop()
        media = self._instance.media_new(path)
        self._player.set_media(media)
        self._attach_vlc_window()
        self._player.play()
        self._player.pause()   # dừng ở frame đầu
        self.btn_play.setEnabled(True)

        # Khởi động timer đọc kích thước video
        self._size_attempts = 0
        self._size_timer.start()

    # ── Đọc kích thước video thực ─────────────────────────────────────────────
    def _try_read_video_size(self):
        """
        Thử đọc kích thước video từ VLC.
        VLC thường cần vài lần poll trước khi trả về giá trị hợp lệ.
        """
        self._size_attempts += 1
        w, h = self._player.video_get_size(0)   # (width, height)
        if w > 0 and h > 0:
            self._size_timer.stop()
            self.video_frame.set_aspect(w, h)
            # Force layout recalculate
            self.video_frame.updateGeometry()
            p = self.video_frame.parentWidget()
            while p:
                p.updateGeometry()
                p = p.parentWidget()
        elif self._size_attempts > 30:
            # Sau 6 giây vẫn không đọc được → dừng, giữ mặc định 16:9
            self._size_timer.stop()

    # ── Controls ──────────────────────────────────────────────────────────────
    def _toggle_play(self):
        state = self._player.get_state()
        if state in (vlc.State.Ended, vlc.State.Stopped):
            # Video đã hết: stop hẳn → play lại từ đầu
            # set_position() không hoạt động ở trạng thái Ended → phải stop rồi play
            self._player.stop()
            self._attach_vlc_window()   # re-attach sau stop
            self._player.play()
            # Seek về đầu sau khi VLC đã init lại (dùng timer nhỏ tránh race condition)
            QTimer.singleShot(150, lambda: self._player.set_time(0))
            self.btn_play.setText("Pause")
        elif self._player.is_playing():
            self._player.pause()
            self.btn_play.setText("Play")
        else:
            self._player.play()
            self.btn_play.setText("Pause")

    def stop(self):
        self._size_timer.stop()
        self._player.stop()
        self.btn_play.setText("Play")
        self.btn_play.setEnabled(False)
        self.slider.setValue(0)
        self.lbl_time.setText("0:00 / 0:00")

    # ── Slider ────────────────────────────────────────────────────────────────
    def _on_slider_press(self):
        self._slider_dragging = True

    def _on_slider_release(self):
        pos = self.slider.value() / 1000.0
        self._player.set_position(pos)
        self._slider_dragging = False

    def _on_slider_moved(self, value: int):
        pos = value / 1000.0
        self._player.set_position(pos)

    # ── Poll timer ────────────────────────────────────────────────────────────
    def _update_ui(self):
        if self._player.get_state() in (vlc.State.Ended, vlc.State.Stopped):
            self.btn_play.setText("Play")

        if self._slider_dragging:
            return

        pos = self._player.get_position()   # 0.0 – 1.0
        if pos < 0:
            pos = 0.0
        self.slider.setValue(int(pos * 1000))

        dur_ms  = self._player.get_length()     # ms
        time_ms = self._player.get_time()       # ms
        if dur_ms > 0:
            self.lbl_time.setText(
                f"{self._ms(time_ms)} / {self._ms(dur_ms)}"
            )

    @staticmethod
    def _ms(ms: int) -> str:
        s = max(ms, 0) // 1000
        return f"{s // 60}:{s % 60:02d}"

    # ── Cleanup ───────────────────────────────────────────────────────────────
    def closeEvent(self, event):
        self._poll_timer.stop()
        self._size_timer.stop()
        self._player.stop()
        super().closeEvent(event)
