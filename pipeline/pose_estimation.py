"""
GĐ1: Pose Estimation — MediaPipe Tasks API với 4 tối ưu tốc độ:
  1. Resize frame → 360p trước khi feed MediaPipe  (~3-4x)
  2. Skip frame N=3 + linear interpolation          (~3x)
  3. Parallel extraction Expert & User              (~1.8x)
  4. Disk cache landmarks (.npy) theo hash video    (lần 2+ ~0s)
  5. extract_async() — cache ngầm ngay khi upload   (không block UI)

Tổng speedup ước tính: 10-15x so với baseline.
Cache: <BASE_DIR>/models/landmark_cache/<hash>.npy
"""
import os
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "loglevel;error")  # suppress FFmpeg H.264 warnings
import hashlib
import cv2
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from concurrent.futures import ProcessPoolExecutor

from config import BASE_DIR, MP_MODEL_COMPLEXITY

# ─── Config tối ưu ────────────────────────────────────────────────────────────
RESIZE_HEIGHT = 360      # 480→360: giảm pixel ~44%, độ chính xác ảnh hưởng nhỏ
SKIP_N        = 3        # 2→3: xử lý mỗi 3 frame, interpolate phần còn lại

# ─── Cache dir ────────────────────────────────────────────────────────────────
_CACHE_DIR = os.path.join(BASE_DIR, "models", "landmark_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)

# ─── Model ────────────────────────────────────────────────────────────────────
_MODEL_NAMES = {
    0: "pose_landmarker_lite.task",
    1: "pose_landmarker_full.task",
    2: "pose_landmarker_heavy.task",
}
_MODEL_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

def _get_model_path() -> str:
    name = _MODEL_NAMES.get(MP_MODEL_COMPLEXITY, _MODEL_NAMES[1])
    path = os.path.join(BASE_DIR, "models", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        url = _MODEL_URLS[MP_MODEL_COMPLEXITY]
        print(f"[PoseEstimation] Downloading model: {name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"[PoseEstimation] Model saved: {path}")
    return path


# ─── Disk cache helpers ────────────────────────────────────────────────────────

def _video_hash(video_path: str) -> str:
    """
    Tạo hash định danh video dựa trên: đường dẫn + kích thước file + mtime.
    Không đọc content file → rất nhanh (<1ms).
    Nếu video thay đổi (mtime hoặc size đổi) → hash mới → tự re-extract.
    """
    stat = os.stat(video_path)
    key  = f"{os.path.abspath(video_path)}|{stat.st_size}|{stat.st_mtime}"
    # Thêm config vào key để cache tự invalid khi đổi SKIP_N/RESIZE_HEIGHT
    key += f"|skip={SKIP_N}|resize={RESIZE_HEIGHT}|model={MP_MODEL_COMPLEXITY}"
    return hashlib.md5(key.encode()).hexdigest()


def _cache_path(video_path: str) -> str:
    return os.path.join(_CACHE_DIR, _video_hash(video_path) + ".npy")


def _load_cache(video_path: str):
    """Trả về numpy array nếu cache tồn tại, None nếu không."""
    cp = _cache_path(video_path)
    if os.path.exists(cp):
        return np.load(cp)
    return None


def _save_cache(video_path: str, landmarks: np.ndarray):
    np.save(_cache_path(video_path), landmarks)


# ─── Top-level function (phải picklable cho Windows multiprocessing) ──────────

def _extract_single(args: tuple) -> np.ndarray:
    """
    Trích xuất landmarks từ 1 video. Hàm module-level để có thể pickle
    và chạy trong subprocess (Windows spawn mode).

    args = (video_path, model_path, resize_height, skip_n)
    Trả về: (T, 33, 3) ndarray.
    Tự động load/save cache.
    """
    import os
    import hashlib
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    video_path, model_path, resize_height, skip_n, cache_dir = args

    # ── Cache check ────────────────────────────────────────────────────────────
    stat = os.stat(video_path)
    cache_key = (f"{os.path.abspath(video_path)}|{stat.st_size}|{stat.st_mtime}"
                 f"|skip={skip_n}|resize={resize_height}")
    cache_file = os.path.join(cache_dir, hashlib.md5(cache_key.encode()).hexdigest() + ".npy")

    if os.path.exists(cache_file):
        print(f"[PoseEstimation] Cache HIT: {os.path.basename(video_path)}")
        return np.load(cache_file)

    print(f"[PoseEstimation] Cache MISS, extracting: {os.path.basename(video_path)}")

    # ── Setup MediaPipe ────────────────────────────────────────────────────────
    BaseOptions    = mp_python.BaseOptions
    PoseLandmarker = mp_vision.PoseLandmarker
    LandmarkerOpts = mp_vision.PoseLandmarkerOptions
    RunningMode    = mp_vision.RunningMode

    options = LandmarkerOpts(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Không mở được video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Tính kích thước resize
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale  = resize_height / max(orig_h, 1)
    new_w  = int(orig_w * scale)
    new_h  = resize_height

    # ── Trích xuất + skip ────────────────────────────────────────────────────
    sampled_indices   = []
    sampled_landmarks = []
    prev_lm   = None
    frame_idx = 0

    _MAX_CONSECUTIVE_FAILURES = 10  # bỏ qua tối đa 10 frame lỗi liên tiếp
    with PoseLandmarker.create_from_options(options) as landmarker:
        consecutive_failures = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    # Đã thử nhiều lần liên tiếp → coi như hết video
                    break
                frame_idx += 1
                continue  # skip frame lỗi, không dừng
            consecutive_failures = 0  # reset khi đọc được frame

            if frame_idx % skip_n == 0:
                small = cv2.resize(frame, (new_w, new_h),
                                   interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                timestamp_ms = int(frame_idx * 1000 / fps)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result   = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.pose_world_landmarks:
                    lm = result.pose_world_landmarks[0]
                    coords = np.array([[p.x, p.y, p.z] for p in lm],
                                      dtype=np.float32)
                    prev_lm = coords
                else:
                    coords = (prev_lm if prev_lm is not None
                              else np.zeros((33, 3), dtype=np.float32))

                sampled_indices.append(frame_idx)
                sampled_landmarks.append(coords)

            frame_idx += 1

    cap.release()

    if not sampled_landmarks:
        raise ValueError(f"Không trích xuất được landmark nào: {video_path}")

    sampled_arr = np.array(sampled_landmarks, dtype=np.float32)  # (S, 33, 3)
    sampled_idx = np.array(sampled_indices,   dtype=np.float32)

    # ── Interpolate full T frames ─────────────────────────────────────────────
    all_indices = np.arange(frame_idx, dtype=np.float32)
    T    = frame_idx
    full = np.zeros((T, 33, 3), dtype=np.float32)
    for kp in range(33):
        for dim in range(3):
            full[:, kp, dim] = np.interp(
                all_indices,
                sampled_idx,
                sampled_arr[:, kp, dim],
            )

    # ── Lưu cache ─────────────────────────────────────────────────────────────
    np.save(cache_file, full)
    print(f"[PoseEstimation] Cached: {os.path.basename(cache_file)}")

    return full   # (T, 33, 3)


# ─── Public API ───────────────────────────────────────────────────────────────

def extract_landmarks(video_path: str,
                      progress_callback=None) -> np.ndarray:
    """Single-video extraction (fallback / dùng trong test)."""
    model_path = _get_model_path()
    return _extract_single((video_path, model_path, RESIZE_HEIGHT, SKIP_N, _CACHE_DIR))


def extract_landmarks_parallel(expert_path: str,
                                user_path: str) -> tuple:
    """
    Trích xuất 2 video song song bằng ProcessPoolExecutor.
    Tự động dùng cache nếu video đã được extract trước đó.
    Trả về: (landmarks_expert, landmarks_user) — mỗi cái shape (T, 33, 3)
    """
    model_path = _get_model_path()
    args_expert = (expert_path, model_path, RESIZE_HEIGHT, SKIP_N, _CACHE_DIR)
    args_user   = (user_path,   model_path, RESIZE_HEIGHT, SKIP_N, _CACHE_DIR)

    with ProcessPoolExecutor(max_workers=2) as executor:
        fut_expert = executor.submit(_extract_single, args_expert)
        fut_user   = executor.submit(_extract_single, args_user)
        landmarks_expert = fut_expert.result()
        landmarks_user   = fut_user.result()

    return landmarks_expert, landmarks_user


def extract_async(video_path: str, on_done=None):
    """
    Chạy extraction trong background thread (non-blocking).
    Dùng cho auto-cache ngay khi upload mà không block UI.

    on_done(landmarks: np.ndarray | None) — callback khi xong.
    Nếu extraction lỗi → gọi on_done(None).
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    def _run():
        try:
            lm = extract_landmarks(video_path)
            if on_done:
                on_done(lm)
        except Exception as e:
            print(f"[extract_async] Lỗi: {e}")
            if on_done:
                on_done(None)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t
