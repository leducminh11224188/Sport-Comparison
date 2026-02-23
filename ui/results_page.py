"""
ResultsPage — Trang 2: Hiển thị kết quả phân tích.
KPI Cards | Video so sánh | Tab Charts | Bảng lệch góc | Top Error Frames
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QTableWidget, QTableWidgetItem, QScrollArea,
    QFrame, QSizePolicy, QHeaderView,
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QColor

from ui.widgets.video_player import VideoPlayerWidget
from ui.widgets.chart_widget import ChartWidget


class ResultsPage(QWidget):
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Scroll area wrapping everything
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        self._content_layout = QVBoxLayout(content)
        self._content_layout.setContentsMargins(32, 20, 32, 32)
        self._content_layout.setSpacing(20)
        scroll.setWidget(content)
        root.addWidget(scroll)

        # Header row
        hdr_row = QHBoxLayout()
        btn_back = QPushButton("← Phân tích mới")
        btn_back.setObjectName("btnBack")
        btn_back.setFixedHeight(36)
        btn_back.clicked.connect(self.back_requested)
        title = QLabel("Kết quả Phân tích")
        title.setObjectName("pageTitle")
        hdr_row.addWidget(btn_back)
        hdr_row.addStretch()
        hdr_row.addWidget(title)
        hdr_row.addStretch()
        self._content_layout.addLayout(hdr_row)

        # Mismatch warning banner (ẩn mặc định)
        self._mismatch_banner = QLabel("")
        self._mismatch_banner.setObjectName("statusLabel")
        self._mismatch_banner.setWordWrap(True)
        self._mismatch_banner.setVisible(False)
        self._mismatch_banner.setStyleSheet(
            "background:#FEE2E2; border-left:5px solid #DC2626;"
            "padding:14px 18px; border-radius:6px;"
            "font-size:14px; font-weight:600; color:#7F1D1D;"
        )
        self._content_layout.addWidget(self._mismatch_banner)

        # KPI Cards
        self._kpi_row = QHBoxLayout()
        self._kpi_row.setSpacing(16)
        self._card_overall = self._make_kpi_card("Tổng thể", "—", "#2563EB")
        self._card_upper   = self._make_kpi_card("Thân trên", "—", "#16A34A")
        self._card_lower   = self._make_kpi_card("Thân dưới", "—", "#D97706")
        for c in (self._card_overall, self._card_upper, self._card_lower):
            self._kpi_row.addWidget(c["frame"])
        self._content_layout.addLayout(self._kpi_row)

        # Video comparison row
        vid_label = QLabel("So sánh Video")
        vid_label.setObjectName("sectionTitle")
        self._content_layout.addWidget(vid_label)

        vid_row = QHBoxLayout()
        vid_row.setSpacing(20)
        self._expert_player = VideoPlayerWidget("Expert")
        self._user_player   = VideoPlayerWidget("User")
        vid_row.addWidget(self._expert_player)
        vid_row.addWidget(self._user_player)
        self._content_layout.addLayout(vid_row)

        # Charts tab
        chart_label = QLabel("Biểu đồ Phân tích")
        chart_label.setObjectName("sectionTitle")
        self._content_layout.addWidget(chart_label)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("chartTabs")
        self.tabs.setMinimumHeight(360)
        self._content_layout.addWidget(self.tabs)

        # Deviation Table
        tbl_label = QLabel("Phân Tích Lệch Góc Khớp")
        tbl_label.setObjectName("sectionTitle")
        self._content_layout.addWidget(tbl_label)

        # Nhận xét tự động bằng ngôn ngữ tự nhiên
        self._lbl_deviation_summary = QLabel("")
        self._lbl_deviation_summary.setObjectName("statusLabel")
        self._lbl_deviation_summary.setWordWrap(True)
        self._lbl_deviation_summary.setStyleSheet(
            "background:#EFF6FF; border-left:4px solid #2563EB;"
            "padding:10px 14px; border-radius:4px; font-size:13px; color:#1E3A5F;"
        )
        self._content_layout.addWidget(self._lbl_deviation_summary)

        self.tbl_deviation = self._make_table(
            ["Khớp", "Chuyên gia (°)", "Người dùng (°)", "Chênh lệch (°)", "Đánh giá"]
        )
        self._content_layout.addWidget(self.tbl_deviation)

        # Error frames table
        err_label = QLabel("Top 5 Thời Điểm Sai Lệch Nhiều Nhất")
        err_label.setObjectName("sectionTitle")
        self._content_layout.addWidget(err_label)

        self.tbl_errors = self._make_table(["Frame #", "Distance", "Mức độ"])
        self.tbl_errors.setFixedHeight(180)
        self._content_layout.addWidget(self.tbl_errors)

    # ── Helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _make_kpi_card(label: str, value: str, accent: str) -> dict:
        frame = QFrame()
        frame.setObjectName("kpiCard")
        frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        frame.setFixedHeight(100)

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        lbl = QLabel(label)
        lbl.setObjectName("kpiLabel")
        lbl.setAlignment(Qt.AlignCenter)

        val = QLabel(value)
        val.setObjectName("kpiValue")
        val.setAlignment(Qt.AlignCenter)
        val.setStyleSheet(f"color:{accent}; font-size:28px; font-weight:700;")

        layout.addWidget(lbl)
        layout.addWidget(val)
        return {"frame": frame, "label_widget": lbl, "value_widget": val}

    @staticmethod
    def _make_table(headers: list) -> QTableWidget:
        t = QTableWidget()
        t.setObjectName("dataTable")
        t.setColumnCount(len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.setAlternatingRowColors(True)
        return t

    # ── Public: populate with results ─────────────────────────────────────────
    def populate(self, results: dict):
        scores  = results["scores"]
        errors  = results.get("peak_errors", [])
        devtbl  = results.get("deviation_table", [])
        charts  = results.get("charts", {})
        ex_path = results["expert_path"]
        us_path = results["user_path"]
        mismatch = results.get("mismatch")

        # ── Mismatch banner ───────────────────────────────────────────────────
        if mismatch and mismatch.get("is_mismatch"):
            level = mismatch["level"]
            icon  = "" if level == "wrong_exercise" else ""
            self._mismatch_banner.setText(f"{icon}  {mismatch['explanation']}")
            self._mismatch_banner.setVisible(True)
        else:
            self._mismatch_banner.setVisible(False)

        # KPI
        self._card_overall["value_widget"].setText(f"{scores['overall']}")
        self._card_upper["value_widget"].setText(f"{scores['upper_body']}")
        self._card_lower["value_widget"].setText(f"{scores['lower_body']}")

        # Videos
        self._expert_player.load(ex_path)
        self._user_player.load(us_path)

        # Charts tabs
        self.tabs.clear()
        if charts:
            tab_defs = [
                ("Sai lệch theo thời gian",  charts["distances"]),
                ("So sanh quỹ đạo",           charts["trajectory"]),
                ("So sánh góc khớp",          charts["joint_angles"]),
                ("Thuật toán hội tụ",         charts["convergence"]),
                ("Quỹ đạo 3D - Chuyên gia",  charts["3d_expert"]),
                ("Quỹ đạo 3D - Người dùng",  charts["3d_user"]),
            ]
            for name, fig in tab_defs:
                w = ChartWidget(fig, show_toolbar=True)
                self.tabs.addTab(w, name)
        else:
            placeholder = QLabel("Không có biểu đồ do bài tập không khớp.")
            placeholder.setAlignment(Qt.AlignCenter)
            placeholder.setStyleSheet("color:#6B7280; font-size:13px;")
            self.tabs.addTab(placeholder, "Biểu đồ")

        # Tạo nhận xét tự động
        self._lbl_deviation_summary.setText(self._make_deviation_summary(devtbl))

        # Deviation table
        self.tbl_deviation.setRowCount(len(devtbl))
        status_colors = {"Tốt": "#D1FAE5", "Khá": "#FEF3C7", "Lệch": "#FEE2E2"}
        for r, row in enumerate(devtbl):
            items = [row["joint"], str(row["expert_deg"]),
                     str(row["user_deg"]), str(row["delta_deg"]), row["status"]]
            bg = status_colors.get(row["status"], "#FFFFFF")
            for c, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(QColor(bg))
                self.tbl_deviation.setItem(r, c, item)

        # Error frames table
        self.tbl_errors.setRowCount(len(errors))
        sev_colors = {"Cao": "#FEE2E2", "Trung bình": "#FEF3C7", "Thấp": "#D1FAE5"}
        for r, err in enumerate(errors):
            items = [str(err["frame"]), f"{err['distance']:.4f}", err["severity"]]
            bg = sev_colors.get(err["severity"], "#FFFFFF")
            for c, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(QColor(bg))
                self.tbl_errors.setItem(r, c, item)

    # ── Deviation summary ─────────────────────────────────────────────────────
    @staticmethod
    def _make_deviation_summary(devtbl: list) -> str:
        if not devtbl:
            return "Không có dữ liệu lệch góc khớp."

        good   = [r for r in devtbl if r["status"] == "Tốt"]
        medium = [r for r in devtbl if r["status"] == "Khá"]
        bad    = [r for r in devtbl if r["status"] == "Lệch"]

        # Khớp lệch lớn nhất
        worst  = max(devtbl, key=lambda r: float(r["delta_deg"]))
        best   = min(devtbl, key=lambda r: float(r["delta_deg"]))

        lines = []

        # Tổng quan
        total = len(devtbl)
        if len(good) == total:
            lines.append("Tuyệt vời! Toàn bộ các khớp đều thực hiện đúng theo chuyên gia.")
        elif len(bad) == 0:
            lines.append(f"Khá tốt! {len(good)}/{total} khớp đạt chuẩn, "
                         f"{len(medium)} khớp cần điều chỉnh nhẹ.")
        elif len(bad) <= 2:
            lines.append(f"{len(good)}/{total} khớp đúng. "
                         f"Có {len(bad)} khớp cần chú ý cải thiện.")
        else:
            lines.append(f"Cần luyện tập thêm — {len(bad)}/{total} khớp còn sai lệch đáng kể.")

        # Khớp tệ nhất
        lines.append(f"Khớp cần cải thiện nhất: {worst['joint']} "
                     f"(lệch {worst['delta_deg']}° so với chuyên gia).")

        # Khớp tốt nhất
        lines.append(f"Khớp thực hiện tốt nhất: {best['joint']} "
                     f"(chỉ lệch {best['delta_deg']}°).")

        # Gợi ý cụ thể cho các khớp sai lệch
        if bad:
            bad_names = ", ".join(r["joint"] for r in bad)
            lines.append(f"Tập trung điều chỉnh: {bad_names}.")

        return "  ".join(lines)
