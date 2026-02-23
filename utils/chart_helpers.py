"""
Chart Helpers — Matplotlib figures (light theme) cho kết quả phân tích.
Mỗi hàm trả về matplotlib.figure.Figure (không lưu file).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Light theme variables
BG   = "#FFFFFF"
CARD = "#F5F7FA"
BLUE = "#2563EB"
GREEN= "#16A34A"
RED  = "#DC2626"
GRAY = "#6B7280"
GRID = "#E5E7EB"

JOINT_LABELS = [
    "Khuỷu Trái", "Khuỷu Phải",
    "Vai Trái",   "Vai Phải",
    "Hông Trái",  "Hông Phải",
    "Gối Trái",   "Gối Phải",
    "Thân Trái",  "Thân Phải",
]


def _base_fig(figsize=(8, 4.5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    ax.set_facecolor(CARD)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="--")
    ax.tick_params(colors=GRAY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    return fig, ax


def _add_subtitle(fig, text: str):
    """Thêm dòng giải thích nhỏ bên dưới tiêu đề."""
    fig.text(0.5, 0.96, text, ha="center", va="top",
             fontsize=8.5, color=GRAY, style="italic")


def plot_distances(distances: np.ndarray) -> plt.Figure:
    """Line chart: per-frame distance giữa aligned expert và user."""
    fig, ax = _base_fig((9, 4.2))
    frames = np.arange(len(distances))

    ax.plot(frames, distances, color=BLUE, linewidth=1.5, label="Sai lệch tư thế")
    ax.fill_between(frames, distances, alpha=0.15, color=BLUE)

    # Đánh dấu peak
    peak_idx = np.argmax(distances)
    ax.axvline(peak_idx, color=RED, linestyle="--", linewidth=1, alpha=0.7)
    ax.annotate(f"Lệch nhiều nhất\n@frame {peak_idx}",
                xy=(peak_idx, distances[peak_idx]),
                xytext=(peak_idx + max(1, len(distances) // 12), distances[peak_idx] * 0.85),
                color=RED, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))

    # Ngưỡng tham chiếu (trung bình)
    mean_d = np.mean(distances)
    ax.axhline(mean_d, color=GREEN, linestyle=":", linewidth=1, alpha=0.7,
               label=f"Trung bình: {mean_d:.3f}")

    ax.set_xlabel("Frame (thời gian đã căn chỉnh)", color=GRAY, fontsize=9)
    ax.set_ylabel("Độ sai lệch tư thế", color=GRAY, fontsize=9)
    ax.set_title("Sai Lệch Tư Thế Theo Thời Gian",
                 color="#1F2937", fontsize=12, fontweight="bold", pad=22)
    _add_subtitle(fig, "Giá trị càng thấp → tư thế người dùng càng giống chuyên gia."
                        "  Vùng đỏ = thời điểm sai lệch nhiều nhất.")
    ax.legend(fontsize=9, framealpha=0.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_trajectory(aligned_X: np.ndarray, aligned_Y: np.ndarray,
                    feature_idx: int = 0) -> plt.Figure:
    """Overlay trajectory của một feature theo thời gian."""
    fig, ax = _base_fig((9, 4.2))
    frames = np.arange(len(aligned_X))
    ax.plot(frames, aligned_X[:, feature_idx], color=BLUE, linewidth=1.5, label="Chuyên gia")
    ax.plot(frames, aligned_Y[:, feature_idx], color=RED, linewidth=1.5,
            label="Người dùng", linestyle="--")

    # Tô nền vùng chênh lệch
    ax.fill_between(frames,
                    aligned_X[:, feature_idx],
                    aligned_Y[:, feature_idx],
                    alpha=0.12, color=RED, label="Vùng lệch")

    ax.set_xlabel("Frame (thời gian đã căn chỉnh bằng CTW)", color=GRAY, fontsize=9)
    ax.set_ylabel("Giá trị đặc trưng (rad)", color=GRAY, fontsize=9)
    ax.set_title("So Sánh Quỹ Đạo Chuyển Động",
                 color="#1F2937", fontsize=12, fontweight="bold", pad=22)
    _add_subtitle(fig, "Hai đường càng gần nhau → chuyển động càng đồng bộ."
                        "  Vùng hồng = khoảng chênh lệch giữa hai người.")
    ax.legend(fontsize=9, framealpha=0.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_joint_angles(aligned_X: np.ndarray, aligned_Y: np.ndarray,
                      n_angles: int = 10) -> plt.Figure:
    """Bar chart: trung bình góc khớp Expert vs User."""
    n = min(n_angles, aligned_X.shape[1], len(JOINT_LABELS))
    labels   = JOINT_LABELS[:n]
    ex_means = np.degrees(np.mean(aligned_X[:, :n], axis=0))
    us_means = np.degrees(np.mean(aligned_Y[:, :n], axis=0))
    deltas   = np.abs(ex_means - us_means)
    x = np.arange(n)
    width = 0.32

    fig, ax = _base_fig((9, 4.5))
    bars_ex = ax.bar(x - width/2, ex_means, width, color=BLUE,  alpha=0.85, label="Chuyên gia")
    bars_us = ax.bar(x + width/2, us_means, width, color=RED,   alpha=0.85, label="Người dùng")

    # Đánh dấu khớp có chênh lệch lớn nhất
    worst = int(np.argmax(deltas))
    ax.annotate(f"Lệch {deltas[worst]:.1f}°",
                xy=(worst, max(ex_means[worst], us_means[worst])),
                xytext=(worst, max(ex_means[worst], us_means[worst]) + 8),
                ha="center", fontsize=8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Góc trung bình (°)", color=GRAY, fontsize=9)
    ax.set_title("Góc Khớp Trung Bình — Chuyên Gia vs Người Dùng",
                 color="#1F2937", fontsize=12, fontweight="bold", pad=22)
    _add_subtitle(fig, "So sánh góc trung bình mỗi khớp trong toàn bộ bài tập."
                        "  Khoảng cách giữa 2 cột = mức độ sai lệch.")
    ax.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_convergence(convergence: list) -> plt.Figure:
    """Line chart: CTW cost qua các iteration."""
    fig, ax = _base_fig((7, 4.2))
    iters = np.arange(1, len(convergence) + 1)
    ax.plot(iters, convergence, color=GREEN, linewidth=2, marker="o", markersize=5)

    # Tô nền để thấy xu hướng giảm
    ax.fill_between(iters, convergence, min(convergence),
                    alpha=0.12, color=GREEN)

    # Đánh dấu điểm hội tụ (nơi giảm < 1%)
    converged_iter = None
    for i in range(1, len(convergence)):
        if abs(convergence[i] - convergence[i-1]) / (abs(convergence[i-1]) + 1e-9) < 0.01:
            converged_iter = i + 1
            break
    if converged_iter:
        ax.axvline(converged_iter, color=RED, linestyle="--", linewidth=1, alpha=0.6)
        ax.text(converged_iter + 0.1, max(convergence) * 0.9,
                f"Hội tụ @iter {converged_iter}", color=RED, fontsize=8)

    ax.set_xlabel("Vòng lặp (iteration)", color=GRAY, fontsize=9)
    ax.set_ylabel("Chi phí căn chỉnh (DTW cost)", color=GRAY, fontsize=9)
    ax.set_title("Quá Trình Hội Tụ Thuật Toán CTW",
                 color="#1F2937", fontsize=12, fontweight="bold", pad=22)
    _add_subtitle(fig, "Chi phí giảm dần → thuật toán đang tìm cách căn chỉnh tốt hơn."
                        "  Đường phẳng = đã hội tụ (kết quả ổn định).")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_3d_trajectory(landmarks: np.ndarray, title: str = "3D Trajectory",
                       keypoints: list = None) -> plt.Figure:
    """
    landmarks: (T, 33, 3) raw (sau filter)
    Vẽ quỹ đạo 3D một số keypoint quan trọng.
    """
    if keypoints is None:
        keypoints = [15, 16, 27, 28]  # cổ tay trái/phải, mắt cá trái/phải

    colors_kp = [BLUE, RED, GREEN, "#F59E0B"]
    labels_kp = ["Cổ tay T", "Cổ tay P", "Mắt cá T", "Mắt cá P"]

    fig = plt.figure(figsize=(7, 5.2), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(CARD)

    for i, kp in enumerate(keypoints):
        if kp >= landmarks.shape[1]:
            continue
        xs = landmarks[:, kp, 0]
        ys = landmarks[:, kp, 1]
        zs = landmarks[:, kp, 2]
        color = colors_kp[i % len(colors_kp)]
        lbl   = labels_kp[i % len(labels_kp)]
        ax.plot(xs, ys, zs, color=color, linewidth=1.2, label=lbl, alpha=0.85)
        ax.scatter(xs[0], ys[0], zs[0], color=color, s=35, zorder=5)

    ax.set_xlabel("X (ngang)", fontsize=8, color=GRAY)
    ax.set_ylabel("Y (đứng)", fontsize=8, color=GRAY)
    ax.set_zlabel("Z (sâu)", fontsize=8, color=GRAY)

    # Tiêu đề thân thiện hơn
    friendly = title.replace("3D Trajectory — Expert",  "Quỹ Đạo 3D — Chuyên Gia") \
                    .replace("3D Trajectory — User",    "Quỹ Đạo 3D — Người Dùng") \
                    .replace("3D Trajectory",            "Quỹ Đạo Chuyển Động 3D")
    ax.set_title(friendly, color="#1F2937", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.01,
             "Đường màu = quỹ đạo di chuyển của cổ tay và mắt cá theo 3 chiều không gian.",
             ha="center", fontsize=8, color=GRAY, style="italic")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
