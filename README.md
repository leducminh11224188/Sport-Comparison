# PoseCompare — Phân tích & So sánh Động tác Thể dục

**Vietnamese** | [English](#posecompare--exercise-motion-analysis--comparison)

---

## Giới thiệu

**PoseCompare** là ứng dụng desktop (PyQt5) phân tích và so sánh động tác thể dục giữa **video chuyên gia** và **video người dùng**. Hệ thống sử dụng pipeline 4 giai đoạn: trích xuất keypoint bằng MediaPipe, làm mượt tín hiệu bằng One Euro Filter, căn chỉnh thời gian bằng Canonical Time Warping (CTW), và chấm điểm dựa trên sai số góc khớp. Kết quả trả về điểm tổng thể, điểm từng vùng cơ thể, bảng lệch góc, và danh sách frame lỗi nặng nhất.

## Yêu cầu hệ thống

- Python 3.9 – 3.11
- Windows 10/11 (64-bit) — pipeline dùng `multiprocessing` với spawn mode của Windows
- RAM tối thiểu 4GB, khuyến nghị 8GB
- Kết nối internet cho lần chạy đầu tiên (tải model MediaPipe, ~5–30MB)

---

## Cài đặt và chạy từ đầu (from scratch)

### Bước 1 — Clone hoặc tải mã nguồn

```bash
git clone <repository-url>
cd nckh
```

Hoặc giải nén thư mục dự án vào vị trí bất kỳ, ví dụ `D:\Workspace\nckh`.

### Bước 2 — Tạo môi trường ảo Python

Khuyến nghị dùng `venv` để tránh xung đột thư viện với các dự án khác:

```bash
python -m venv .venv
```

### Bước 3 — Kích hoạt môi trường ảo

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat
```

Sau khi kích hoạt, dấu nhắc lệnh sẽ có tiền tố `(.venv)`.

### Bước 4 — Cài đặt các thư viện phụ thuộc

```bash
pip install -r requirements.txt
```

Lệnh này cài đặt tất cả các thư viện cần thiết:

| Thư viện | Phiên bản tối thiểu | Mục đích |
|---|---|---|
| PyQt5 | 5.15.0 | Giao diện desktop |
| python-vlc | 3.0.0 | Phát video trong UI |
| mediapipe | 0.10.0 | Trích xuất keypoint |
| opencv-python | 4.8.0 | Đọc/xử lý video |
| numpy | 1.24.0 | Xử lý mảng số |
| scipy | 1.10.0 | SVD (CCA trong CTW) |
| matplotlib | 3.7.0 | Vẽ biểu đồ kết quả |
| scikit-learn | 1.2.0 | Tiện ích ML bổ sung |
| numba | 0.57.0 | JIT compile DTW (~30x nhanh hơn) |

### Bước 5 — Chạy ứng dụng

```bash
python main.py
```

Lần chạy **đầu tiên** sẽ tự động tải model MediaPipe về thư mục `models/`. Lần chạy **tiếp theo** dùng model đã tải sẵn, khởi động gần như tức thì.

Numba JIT cũng sẽ biên dịch hàm DTW lần đầu (~1–2 giây), sau đó được cache lại tự động.

### Bước 6 — Sử dụng ứng dụng

1. Trên tab **Upload**, nhấn nút chọn video chuyên gia và video người dùng.
2. Chọn bài tập từ danh sách.
3. Nhấn **Phân tích** để chạy toàn bộ pipeline.
4. Xem kết quả trên tab **Kết quả**: điểm số, biểu đồ, bảng lệch góc, top frame lỗi.

---

## Cấu trúc thư mục

```
nckh/
├── main.py                  # Entry point
├── config.py                # Cấu hình toàn cục
├── requirements.txt
├── pipeline/
│   ├── pose_estimation.py   # Giai đoạn 1: Trích xuất keypoint
│   ├── preprocessing.py     # Giai đoạn 2: Lọc + trích xuất đặc trưng
│   ├── ctw.py               # Giai đoạn 3: Căn chỉnh thời gian (CTW)
│   ├── scoring.py           # Giai đoạn 4: Chấm điểm & phát hiện lỗi
│   └── live_scorer.py       # Chấm điểm thời gian thực (webcam)
├── core/
│   └── worker.py            # QThread worker chạy pipeline ngầm
├── ui/
│   ├── main_window.py       # Cửa sổ chính
│   ├── upload_page.py       # Trang upload video
│   ├── results_page.py      # Trang hiển thị kết quả
│   ├── live_page.py         # Trang chấm điểm trực tiếp
│   └── style.qss            # Stylesheet PyQt5
├── utils/
│   ├── chart_helpers.py     # Vẽ biểu đồ matplotlib
│   └── exercise_db.py       # Cơ sở dữ liệu bài tập
├── models/
│   ├── exercise_db.json     # Dữ liệu bài tập (JSON)
│   └── landmark_cache/      # Cache keypoint (tự tạo khi chạy)
├── uploads/                 # Thư mục lưu video upload tạm
└── charts/                  # Thư mục lưu biểu đồ xuất ra
```

---

## Chi tiết thuật toán Pipeline

Pipeline xử lý gồm 4 giai đoạn nối tiếp nhau:

```
Video Chuyên gia ─┐
                  ├─► [GĐ1] Pose Estimation ─► [GĐ2] Preprocessing ─► [GĐ3] CTW ─► [GĐ4] Scoring
Video Người dùng ─┘
```

### Giai đoạn 1 — Trích xuất Keypoint (Pose Estimation)

**File:** `pipeline/pose_estimation.py`

Sử dụng **MediaPipe Pose Landmarker** (Tasks API) để trích xuất tọa độ 3D của 33 keypoint cơ thể từ mỗi frame video. Kết quả là mảng shape `(T, 33, 3)` — T frame, 33 điểm, tọa độ (x, y, z) trong không gian thực (đơn vị meter, gốc tọa độ tại hông). Để tăng tốc, pipeline áp dụng resize frame xuống 360p, bỏ qua mỗi 3 frame rồi nội suy tuyến tính để khôi phục, chạy song song hai video trên hai process riêng, và cache kết quả trên đĩa để lần sau không cần extract lại.

---

### Giai đoạn 2 — Tiền xử lý và Trích xuất Đặc trưng (Preprocessing)

**File:** `pipeline/preprocessing.py`

Đầu vào: `(T, 33, 3)` raw landmarks — Đầu ra: `(T, 40)` feature vector

Raw landmark được làm mượt bằng **One Euro Filter** (bộ lọc thích nghi: cutoff tăng khi chuyển động nhanh để giảm trễ, giảm khi ổn định để lọc nhiễu tốt hơn). Từ landmark đã lọc, trích xuất hai nhóm đặc trưng:

- **10 góc khớp** (radian): khuỷu tay trái/phải, vai trái/phải, hông trái/phải, đầu gối trái/phải, độ nghiêng thân trái/phải — tính bằng công thức: `θ = arccos((b→a · b→c) / (‖b→a‖ · ‖b→c‖))`
- **10 vector đoạn xương** (3D unit vector mỗi xương): cánh tay, cẳng tay, thân, đùi, cẳng chân hai bên → 10 × 3 = 30 chiều

Tổng: **40 chiều** feature per frame.

---

### Giai đoạn 3 — Căn chỉnh Thời gian bằng CTW (Canonical Time Warping)

**File:** `pipeline/ctw.py`

#### Bài toán và động lực

Hai người tập cùng bài tập nhưng ở tốc độ khác nhau: chuyên gia thực hiện trong T_x frame, người dùng trong T_y frame (T_x ≠ T_y). Nếu so sánh thẳng frame-by-frame, ta đang so sánh các khoảnh khắc thời gian không tương ứng nhau, dẫn đến điểm số sai.

Cần tìm một **ánh xạ thời gian** φ: {1,…,T_x} → {1,…,T_y} sao cho frame thứ i của chuyên gia được ghép với frame φ(i) của người dùng — tức là hai frame tương ứng nhau về **pha chuyển động**, không phải về mốc thời gian tuyệt đối.

#### Dynamic Time Warping (DTW)

DTW là nền tảng của CTW. Cho hai chuỗi **X** = (x₁, …, x_{T_x}) ∈ ℝ^D và **Y** = (y₁, …, y_{T_y}) ∈ ℝ^D, DTW tìm **warping path** W = {(i₁,j₁), (i₂,j₂), …, (i_L,j_L)} tối thiểu hóa:

$$DTW(X, Y) = \min_W \sum_{(i,j) \in W} d(x_i, y_j)$$

trong đó d(x_i, y_j) = ‖x_i − y_j‖₂ là khoảng cách Euclidean giữa hai frame, và W phải thỏa 3 ràng buộc:

- **Biên**: W bắt đầu tại (1,1) và kết thúc tại (T_x, T_y)
- **Đơn điệu**: i_{k+1} ≥ i_k và j_{k+1} ≥ j_k (thời gian không đi ngược)
- **Liên tục**: (i_{k+1} − i_k, j_{k+1} − j_k) ∈ {(1,0), (0,1), (1,1)} (không nhảy cách)

**Giải bằng quy hoạch động:** Định nghĩa ma trận tích lũy D(i, j) là chi phí nhỏ nhất để đi từ (1,1) đến (i,j):

$$D(1,1) = d(x_1, y_1)$$
$$D(i,1) = d(x_i, y_1) + D(i-1, 1), \quad i > 1$$
$$D(1,j) = d(x_1, y_j) + D(1, j-1), \quad j > 1$$
$$D(i,j) = d(x_i, y_j) + \min\{D(i-1,j-1),\ D(i-1,j),\ D(i,j-1)\}$$

Warping path tối ưu được truy ngược (backtrack) từ D(T_x, T_y) về D(1,1) bằng cách tại mỗi ô (i, j) chọn ô tiền nhiệm có giá trị nhỏ nhất trong ba ô (i−1,j−1), (i−1,j), (i,j−1). Độ phức tạp: **O(T_x · T_y)** cả thời gian lẫn bộ nhớ.

**Ví dụ minh họa warping path:**
```
    Y:  y1  y2  y3  y4  y5
X: x1 [ *]  .   .   .   .
   x2 [  ] [* ] .   .   .
   x3    .  [ ] [*] .   .
   x4    .   .  [ ] [*] .
   x5    .   .   .  [ ] [*]
```
Path (*) ánh xạ x2→y2, x3→y3, x3→y4 (x3 khớp với hai frame y3 và y4 liên tiếp — tức chuyên gia "chậm" ở đó).

**Hạn chế của DTW đơn thuần:** DTW so sánh trực tiếp trong không gian đặc trưng gốc (40 chiều). Khi hai người có tầm vóc, tỉ lệ cơ thể khác nhau, cùng bài tập nhưng feature vector vẫn lệch nhau ngay cả khi căn chỉnh đúng pha. DTW không xử lý được sự khác biệt này.

#### Canonical Time Warping (CTW)

CTW mở rộng DTW bằng cách đồng thời tối ưu cả **không gian chiếu** và **warping path**. Thay vì so sánh **X** và **Y** trực tiếp, CTW chiếu chúng sang một không gian dùng chung qua Canonical Correlation Analysis (CCA), rồi chạy DTW trong không gian đó.

Bài toán CTW tối ưu đồng thời:

$$\min_{V_x,\, V_y,\, W} \sum_{(i,j) \in W} \|V_x^\top x_i - V_y^\top y_j\|_2$$

trong đó V_x ∈ ℝ^{D×k}, V_y ∈ ℝ^{D×k} là các ma trận chiếu và W là warping path. Bài toán này không lồi, nhưng được giải bằng **xen kẽ** hai bước:

**Bước A — Cố định path W, tối ưu V_x và V_y (CCA):**

Gọi X_w, Y_w là hai chuỗi sau khi đã warp theo path W hiện tại (cùng độ dài L). CCA tìm V_x, V_y để cực đại tương quan chính tắc:

$$\max_{V_x, V_y} \frac{\text{tr}(V_x^\top \tilde{X}_w^\top \tilde{Y}_w V_y)}{\|V_x\| \cdot \|V_y\|}$$

trong đó $\tilde{X}_w = X_w - \bar{X}_w$ (đã trừ mean). Giải bằng **SVD của ma trận cross-covariance**:

$$C = \tilde{X}_w^\top \tilde{Y}_w = U \Sigma V^\top$$

Thì V_x = U[:, :k] và V_y = V[:, :k] là k cột đầu của U và V tương ứng với k singular value lớn nhất. Chiều k = 8 là siêu tham số (CTW_N_COMPONENTS).

Vật lý: CCA tìm k hướng trong không gian đặc trưng mà trên đó tín hiệu của chuyên gia và người dùng **dao động cùng chiều nhất**. Ví dụ: hướng V_x[:,0] trong không gian của chuyên gia tương ứng chính xác với hướng V_y[:,0] trong không gian của người dùng.

**Bước B — Cố định V_x và V_y, tối ưu path W (DTW):**

Chiếu: X_p = X_w · V_x ∈ ℝ^{L×k}, Y_p = Y_w · V_y ∈ ℝ^{L×k}.

Chạy DTW trên hai chuỗi đã chiếu X_p và Y_p. Vì k ≪ D (8 ≪ 40), DTW giờ chạy trong không gian nhỏ hơn và nhiễu hơn nhưng phản ánh đúng cấu trúc tương quan chính tắc.

Warping path mới thu được dùng để cập nhật X_w và Y_w cho vòng lặp tiếp theo:
$$X_w \leftarrow X_w[\text{path}[:,0]], \quad Y_w \leftarrow Y_w[\text{path}[:,1]]$$

**Sơ đồ vòng lặp CTW:**
```
Khởi tạo: X_w = uniform-warp(X, Ty), Y_w = Y

for t = 1, 2, ..., N_iter:
    (1) C = X̃_w^T · Ỹ_w
        U,Σ,V^T = SVD(C)
        Vx = U[:, :k],  Vy = V[:, :k]
    (2) Xp = X_w @ Vx,  Yp = Y_w @ Vy
        D, path = DTW(Xp, Yp)
    (3) X_w = X_w[path[:,0]]
        Y_w = Y_w[path[:,1]]
    convergence.append(D[L-1, L-1])

trả về X_w, Y_w (đã căn chỉnh tối ưu)
```

**Tại sao CTW tốt hơn DTW thuần?** DTW so sánh trực tiếp trong không gian gốc — rất nhạy cảm với sự khác biệt tỉ lệ cơ thể. CTW chiếu vào không gian CCA trước, loại bỏ sự khác biệt về scale và độ lớn, chỉ giữ lại **cấu trúc tương quan về pha chuyển động** — phù hợp hơn nhiều khi so sánh chuyển động giữa hai người khác nhau về thể hình.

**Chi phí tính toán:** mỗi iteration tốn O(L·D·k) cho CCA (SVD) + O(L²·k) cho DTW. Hàm DTW được biên dịch bằng Numba JIT để tăng tốc ~30× so với Python thuần.

---

### Giai đoạn 4 — Chấm điểm và Phát hiện Lỗi (Scoring)

**File:** `pipeline/scoring.py`

Đầu vào: `aligned_X` và `aligned_Y` — cùng shape `(L, 40)`

**Bước 4a — Phát hiện bài tập không khớp (Exercise Mismatch)**

Trước khi chấm điểm, hệ thống kiểm tra xem hai video có cùng bài tập không bằng **Spearman Rank Correlation** của "activity profile" (biên độ dao động từng góc khớp).

```
std_expert[i] = std(feat_expert[:, i])    # "dấu vân tay" bài tập expert
std_user[i]   = std(feat_user[:, i])

ρ = spearmanr(std_expert, std_user)
similarity = (ρ + 1) / 2 × 100           # ánh xạ [-1,+1] → [0%,100%]
```

Ngưỡng phán quyết:
- `ρ < 0.30` → Sai bài tập hoàn toàn
- `0.30 ≤ ρ < 0.55` → Sai hình thức nghiêm trọng
- `ρ ≥ 0.55` → Okay, tiến hành chấm điểm

**Bước 4b — Tính điểm bằng Gaussian MAE**

```
diffs = |aligned_X - aligned_Y|          # (L, 40)
angle_diffs = diffs[:, :10]             # chỉ dùng 10 góc (đơn vị radian)

overall_mae = mean(angle_diffs)
upper_mae   = mean(diffs[:, :5])        # 5 góc thân trên
lower_mae   = mean(diffs[:, 5:10])      # 5 góc thân dưới

score = exp(-0.5 × (mae / σ)²) × 100   # σ = 0.3 rad ≈ 17°
```

Công thức Gaussian chuyển MAE (radian) thành điểm 0–100: lệch 0° → 100 điểm, lệch 17° → ~60 điểm, lệch 34° → ~14 điểm.

**Bước 4c — Phát hiện frame lỗi nặng nhất (Peak Error Detection)**

```
distances[t] = ||angle_diffs[t]||₂         # L2 norm của 10 góc tại frame t
top_k_frames = argsort(distances)[::-1][:5]
```

Mức độ lỗi của mỗi frame:
- `distance / max_distance > 0.75` → Cao
- `distance / max_distance > 0.40` → Trung bình
- còn lại → Thấp

**Bước 4d — Bảng lệch góc chi tiết (Deviation Table)**

Với mỗi trong 10 góc khớp:
```
expert_avg_deg = degrees(mean(aligned_X[:, i]))
user_avg_deg   = degrees(mean(aligned_Y[:, i]))
delta_deg      = |expert_avg_deg - user_avg_deg|
```
Đánh giá: `delta < 5°` → Tốt, `delta < 15°` → Khá, còn lại → Lệch.

---

## Cấu hình

Tất cả tham số có thể điều chỉnh trong `config.py`:

| Tham số | Mặc định | Mô tả |
|---|---|---|
| `MP_MODEL_COMPLEXITY` | 1 | 0=lite, 1=full, 2=heavy |
| `CTW_N_ITER` | 10 | Số vòng lặp CTW |
| `CTW_N_COMPONENTS` | 8 | Số chiều CCA |
| `SCORE_SIGMA` | 0.3 | Ngưỡng Gaussian (radian) |
| `TOP_K_ERRORS` | 5 | Số frame lỗi hiển thị |
| `ONE_EURO_BETA` | 0.0 | Độ nhạy tốc độ của filter |

---

---

# PoseCompare — Exercise Motion Analysis & Comparison

**[Tiếng Việt](#posecompare--phân-tích--so-sánh-động-tác-thể-dục)** | **English**

---

## Overview

**PoseCompare** is a desktop application (PyQt5) that analyzes and compares exercise movements between an **expert video** and a **user video**. The system uses a 4-stage pipeline: keypoint extraction via MediaPipe, signal smoothing via One Euro Filter, temporal alignment via Canonical Time Warping (CTW), and scoring based on joint angle error. The output includes an overall score, per-body-region scores, a joint angle deviation table, and a list of the worst error frames.

## System Requirements

- Python 3.9 – 3.11
- Windows 10/11 (64-bit) — pipeline uses `multiprocessing` with Windows spawn mode
- Minimum 4GB RAM, 8GB recommended
- Internet connection on first run (to download MediaPipe model, ~5–30MB)

---

## Installation and Setup (from scratch)

### Step 1 — Clone or download the source code

```bash
git clone <repository-url>
cd nckh
```

Or extract the project folder to any location, e.g. `D:\Workspace\nckh`.

### Step 2 — Create a Python virtual environment

Using `venv` is recommended to avoid library conflicts with other projects:

```bash
python -m venv .venv
```

### Step 3 — Activate the virtual environment

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat
```

After activation, the command prompt will show the `(.venv)` prefix.

### Step 4 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs all required libraries:

| Library | Min Version | Purpose |
|---|---|---|
| PyQt5 | 5.15.0 | Desktop GUI |
| python-vlc | 3.0.0 | Video playback in UI |
| mediapipe | 0.10.0 | Keypoint extraction |
| opencv-python | 4.8.0 | Video reading/processing |
| numpy | 1.24.0 | Array operations |
| scipy | 1.10.0 | SVD (CCA inside CTW) |
| matplotlib | 3.7.0 | Result chart rendering |
| scikit-learn | 1.2.0 | Additional ML utilities |
| numba | 0.57.0 | JIT-compile DTW (~30x speedup) |

### Step 5 — Run the application

```bash
python main.py
```

On the **first run**, the MediaPipe model will be downloaded automatically to `models/`. On **subsequent runs**, the cached model is used and startup is nearly instant.

Numba JIT will also compile the DTW function on first run (~1–2 seconds) and cache it automatically thereafter.

### Step 6 — Using the application

1. On the **Upload** tab, select the expert video and the user video.
2. Choose the exercise type from the dropdown.
3. Click **Analyze** to run the full pipeline.
4. View results on the **Results** tab: scores, charts, joint deviation table, top error frames.

---

## Project Structure

```
nckh/
├── main.py                  # Application entry point
├── config.py                # Global configuration
├── requirements.txt
├── pipeline/
│   ├── pose_estimation.py   # Stage 1: Keypoint extraction
│   ├── preprocessing.py     # Stage 2: Filtering + feature extraction
│   ├── ctw.py               # Stage 3: Temporal alignment (CTW)
│   ├── scoring.py           # Stage 4: Scoring & error detection
│   └── live_scorer.py       # Real-time scoring (webcam)
├── core/
│   └── worker.py            # QThread worker running pipeline in background
├── ui/
│   ├── main_window.py       # Main window
│   ├── upload_page.py       # Video upload page
│   ├── results_page.py      # Results display page
│   ├── live_page.py         # Live scoring page
│   └── style.qss            # PyQt5 stylesheet
├── utils/
│   ├── chart_helpers.py     # Matplotlib chart helpers
│   └── exercise_db.py       # Exercise database helper
├── models/
│   ├── exercise_db.json     # Exercise database (JSON)
│   └── landmark_cache/      # Landmark cache (auto-created at runtime)
├── uploads/                 # Temporary video upload directory
└── charts/                  # Output chart directory
```

---

## Algorithm Pipeline — Detailed Explanation

The processing pipeline consists of 4 sequential stages:

```
Expert Video ─┐
              ├─► [Stage 1] Pose Estimation ─► [Stage 2] Preprocessing ─► [Stage 3] CTW ─► [Stage 4] Scoring
User Video  ──┘
```

### Stage 1 — Keypoint Extraction (Pose Estimation)

**File:** `pipeline/pose_estimation.py`

Uses **MediaPipe Pose Landmarker** (Tasks API) to extract 3D coordinates of 33 body keypoints from each video frame. Output is an array of shape `(T, 33, 3)` — T frames, 33 keypoints, (x, y, z) in world space (meters, origin at the hips). For speed, the pipeline resizes frames to 360p, processes only every 3rd frame then linearly interpolates to restore the full sequence, runs both videos in parallel across two subprocesses, and caches results to disk so re-analysis of the same video is near-instant.

---

### Stage 2 — Preprocessing & Feature Extraction

**File:** `pipeline/preprocessing.py`

Input: `(T, 33, 3)` raw landmarks — Output: `(T, 40)` feature vector

Raw landmarks are smoothed by the **One Euro Filter** (cutoff frequency adapts to signal velocity: rises during fast movement to reduce lag, drops during stillness to suppress noise). From the smoothed landmarks, two feature groups are extracted:

- **10 joint angles** (radians): left/right elbow, left/right shoulder, left/right hip, left/right knee, left/right torso tilt — computed as `θ = arccos((b→a · b→c) / (‖b→a‖ · ‖b→c‖))`.
- **10 bone segment unit vectors** (3D per bone): upper arm, forearm, torso, thigh, shin on each side → 10 × 3 = 30 dims.

Total: **40-dimensional** feature vector per frame.

---

### Stage 3 — Temporal Alignment via CTW (Canonical Time Warping)

**File:** `pipeline/ctw.py`

#### Problem and Motivation

Two people performing the same exercise may take different amounts of time: the expert finishes in T_x frames, the user in T_y frames (T_x ≠ T_y). A naive frame-by-frame comparison would pair temporally mismatched moments, corrupting the score.

What we need is a **time mapping** φ: {1,…,T_x} → {1,…,T_y} that pairs frame i of the expert with frame φ(i) of the user based on **movement phase**, not clock time.

#### Dynamic Time Warping (DTW)

DTW is the mathematical foundation of CTW. Given two sequences **X** = (x₁,…,x_{T_x}) ∈ ℝ^D and **Y** = (y₁,…,y_{T_y}) ∈ ℝ^D, DTW finds a **warping path** W = {(i₁,j₁),…,(i_L,j_L)} that minimizes total pairwise distance:

$$DTW(X, Y) = \min_W \sum_{(i,j) \in W} \|x_i - y_j\|_2$$

subject to three constraints on W:

- **Boundary**: W starts at (1,1) and ends at (T_x, T_y).
- **Monotonicity**: i_{k+1} ≥ i_k and j_{k+1} ≥ j_k (time never goes backward).
- **Continuity**: (i_{k+1}−i_k, j_{k+1}−j_k) ∈ {(1,0),(0,1),(1,1)} (no skipped frames).

**Solution by dynamic programming:** Define the cumulative-cost matrix D(i,j) as the minimum cost to align prefixes x_{1:i} and y_{1:j}:

$$D(1,1) = \|x_1 - y_1\|_2$$
$$D(i,1) = \|x_i - y_1\|_2 + D(i-1,1), \quad i > 1$$
$$D(1,j) = \|x_1 - y_j\|_2 + D(1,j-1), \quad j > 1$$
$$D(i,j) = \|x_i - y_j\|_2 + \min\bigl\{D(i-1,j-1),\ D(i-1,j),\ D(i,j-1)\bigr\}$$

The optimal warping path is recovered by backtracking from D(T_x, T_y) to D(1,1), at each cell greedily picking the predecessor with minimum accumulated cost. Time and space complexity: **O(T_x · T_y)**.

**Key intuition:** A frame can be matched to multiple consecutive frames of the other sequence (many-to-one mapping), capturing the natural elastic deformation between two time series of different speeds.

**Limitation of plain DTW:** When comparing two people of different body proportions, their raw feature vectors differ in scale even when their movements are in perfect phase. DTW has no mechanism to normalize this inter-person variability.

#### Canonical Time Warping (CTW)

CTW extends DTW by jointly optimizing both the **projection space** and the **warping path**. Instead of comparing **X** and **Y** directly, CTW first projects them into a shared latent space via Canonical Correlation Analysis (CCA), then runs DTW in that space.

The CTW objective is:

$$\min_{V_x,\, V_y,\, W} \sum_{(i,j) \in W} \|V_x^\top x_i - V_y^\top y_j\|_2$$

where V_x ∈ ℝ^{D×k} and V_y ∈ ℝ^{D×k} are linear projection matrices and W is the warping path. This is non-convex, but solved by **alternating optimization**:

**Step A — Fix path W, update projections V_x and V_y via CCA:**

Let X_w, Y_w be the two sequences after warping by the current path W (both of length L). CCA finds V_x, V_y that maximize canonical correlation:

$$\max_{V_x, V_y} \operatorname{tr}\!\left(V_x^\top \tilde{X}_w^\top \tilde{Y}_w V_y\right)$$

where $\tilde{X}_w = X_w - \bar{X}_w$ (mean-centered). This is solved via **SVD of the cross-covariance matrix**:

$$C = \tilde{X}_w^\top \tilde{Y}_w = U\,\Sigma\,V^\top$$

Then V_x = U[:, :k] and V_y = V[:, :k] — the k columns corresponding to the k largest singular values. Here k = 8 (CTW_N_COMPONENTS).

**Physical meaning:** CCA finds k directions in feature space along which the expert's signal and the user's signal **co-vary maximally**. The direction V_x[:,0] in the expert's space maps to V_y[:,0] in the user's space — both capture the same underlying movement component, regardless of body-size differences.

**Step B — Fix projections V_x and V_y, update path W via DTW:**

Project: X_p = X_w · V_x ∈ ℝ^{L×k}, Y_p = Y_w · V_y ∈ ℝ^{L×k}.

Run DTW on the projected sequences X_p and Y_p. Because k ≪ D (8 ≪ 40), the DTW cost matrix is now computed in a lower-dimensional, noise-reduced canonical space. The new path W updates X_w and Y_w for the next iteration:

$$X_w \leftarrow X_w[W[:,0]], \quad Y_w \leftarrow Y_w[W[:,1]]$$

**CTW iteration diagram:**
```
Initialize: X_w = uniform-warp(X, Ty),  Y_w = Y

for t = 1, 2, ..., N_iter:
    (A)  C  = X̃_w^T · Ỹ_w
         U,Σ,V^T = SVD(C)
         Vx = U[:,:k],   Vy = V[:,:k]
    (B)  Xp = X_w @ Vx,  Yp = Y_w @ Vy
         D, path = DTW(Xp, Yp)              # O(L² · k)
    (C)  X_w = X_w[path[:,0]]
         Y_w = Y_w[path[:,1]]
    convergence.append( D[-1,-1] )          # track cost per iteration

return X_w, Y_w    # optimally aligned, same length L
```

**Why CTW outperforms plain DTW:** DTW in raw feature space is sensitive to inter-person scale differences. CTW's CCA step normalizes this — it projects both sequences onto axes of maximal mutual correlation, leaving only the shared phase structure of the movement. This makes the subsequent DTW alignment far more robust when comparing two people of different body proportions or movement amplitudes.

**Computational cost:** Each iteration costs O(L·D·k) for SVD + O(L²·k) for DTW. The DTW kernel is JIT-compiled with Numba for ~30× speedup.

---

### Stage 4 — Scoring & Error Detection

**File:** `pipeline/scoring.py`

Input: `aligned_X` and `aligned_Y` — both shape `(L, 40)`

**Step 4a — Exercise Mismatch Detection**

Before scoring, the system checks whether both videos contain the same exercise type using **Spearman Rank Correlation** on the "activity profile" (standard deviation of each joint angle).

```
std_expert[i] = std(feat_expert[:, i])    # exercise "fingerprint"
std_user[i]   = std(feat_user[:, i])

ρ = spearmanr(std_expert, std_user)
similarity = (ρ + 1) / 2 × 100           # maps [-1,+1] → [0%,100%]
```

Decision thresholds:
- `ρ < 0.30` → Completely wrong exercise
- `0.30 ≤ ρ < 0.55` → Severely wrong form
- `ρ ≥ 0.55` → OK, proceed to scoring

**Step 4b — Gaussian MAE Scoring**

```
diffs       = |aligned_X - aligned_Y|         # (L, 40)
angle_diffs = diffs[:, :10]                   # use only 10 angles (radians)

overall_mae = mean(angle_diffs)
upper_mae   = mean(diffs[:, :5])              # 5 upper-body angles
lower_mae   = mean(diffs[:, 5:10])            # 5 lower-body angles

score = exp(-0.5 × (mae / σ)²) × 100         # σ = 0.3 rad ≈ 17°
```

The Gaussian formula converts MAE (in radians) to a 0–100 score: 0° deviation → 100 pts, 17° deviation → ~60 pts, 34° deviation → ~14 pts.

**Step 4c — Peak Error Frame Detection**

```
distances[t] = ||angle_diffs[t]||₂              # L2 norm of 10 angles at frame t
top_k_frames = argsort(distances)[::-1][:5]
```

Severity per frame:
- `distance / max_distance > 0.75` → High
- `distance / max_distance > 0.40` → Medium
- otherwise → Low

**Step 4d — Per-joint Angle Deviation Table**

For each of the 10 joint angles:
```
expert_avg_deg = degrees(mean(aligned_X[:, i]))
user_avg_deg   = degrees(mean(aligned_Y[:, i]))
delta_deg      = |expert_avg_deg - user_avg_deg|
```
Ratings: `delta < 5°` → Good, `delta < 15°` → Fair, otherwise → Off.

---

## Configuration

All tunable parameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `MP_MODEL_COMPLEXITY` | 1 | 0=lite, 1=full, 2=heavy |
| `CTW_N_ITER` | 10 | Number of CTW iterations |
| `CTW_N_COMPONENTS` | 8 | CCA projection dimensions |
| `SCORE_SIGMA` | 0.3 | Gaussian sigma threshold (radians) |
| `TOP_K_ERRORS` | 5 | Number of error frames to display |
| `ONE_EURO_BETA` | 0.0 | Filter speed-sensitivity coefficient |

---

## Troubleshooting

**Model not downloading** — Check internet connection. The model (~5–30MB) is downloaded from Google Storage to `models/` on first run.

**`[h264 @ ...]` warnings in terminal** — Harmless FFmpeg log messages suppressed by `OPENCV_FFMPEG_CAPTURE_OPTIONS=loglevel;error`. They do not affect results.

**Numba compilation error** — Ensure numba version ≥ 0.57.0 and that your Python version is supported. Delete `__pycache__` and retry.

**`ProcessPoolExecutor` hangs on Windows** — Ensure `if __name__ == "__main__":` guard is present in `main.py` (it is). Do not run `main.py` from within a Jupyter notebook.

**Out-of-memory during extraction** — Reduce `RESIZE_HEIGHT` (e.g. to 240) or increase `SKIP_N` (e.g. to 4) in `config.py`.
