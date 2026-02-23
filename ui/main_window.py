"""
MainWindow — QMainWindow với QStackedWidget quản lý ba trang:
  0: UploadPage
  1: ResultsPage
  2: LiveTrainingPage
"""
from PyQt5.QtWidgets import QMainWindow, QStackedWidget, QMessageBox
from PyQt5.QtCore import Qt
import numpy as np

from ui.upload_page  import UploadPage
from ui.results_page import ResultsPage
from ui.live_page    import LiveTrainingPage
from core.worker     import PipelineWorker
from config          import APP_TITLE, WIN_WIDTH, WIN_HEIGHT


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(WIN_WIDTH, WIN_HEIGHT)
        self.setMinimumSize(900, 600)

        self._worker = None

        # ── Pages ──────────────────────────────────────────────────────────
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.upload_page  = UploadPage()
        self.results_page = ResultsPage()
        self.live_page    = LiveTrainingPage()

        self.stack.addWidget(self.upload_page)   # index 0
        self.stack.addWidget(self.results_page)  # index 1
        self.stack.addWidget(self.live_page)     # index 2

        # ── Signals ────────────────────────────────────────────────────────
        self.upload_page.analyze_requested.connect(self._start_pipeline)
        self.upload_page.live_requested.connect(self._go_live)
        self.results_page.back_requested.connect(self._go_upload)
        self.live_page.back_requested.connect(self._go_upload)

    # ── Navigation ────────────────────────────────────────────────────────────
    def _go_upload(self):
        self.upload_page.reset()
        self.stack.setCurrentIndex(0)

    def _go_results(self):
        self.stack.setCurrentIndex(1)

    def _go_live(self):
        self.live_page.refresh_library()
        self.stack.setCurrentIndex(2)

    # ── Pipeline ──────────────────────────────────────────────────────────────
    def _start_pipeline(self, expert_path: str, user_path: str,
                        joint_triplet,
                        preloaded_expert_lm,
                        preloaded_user_lm):
        self._worker = PipelineWorker(
            expert_path, user_path, joint_triplet,
            preloaded_expert_lm=preloaded_expert_lm,
            preloaded_user_lm=preloaded_user_lm,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, percent: int, message: str):
        self.upload_page.update_progress(percent, message)

    def _on_finished(self, results: dict):
        self.results_page.populate(results)
        self._go_results()

    def _on_error(self, tb: str):
        self.upload_page.update_progress(0, "Lỗi pipeline!")
        self.upload_page.btn_analyze.setEnabled(True)
        box = QMessageBox(self)
        box.setWindowTitle("Lỗi Pipeline")
        box.setIcon(QMessageBox.Critical)
        box.setText("Pipeline gặp lỗi. Xem chi tiết bên dưới:")
        box.setDetailedText(tb)
        box.exec_()
