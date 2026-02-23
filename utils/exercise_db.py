"""
ExerciseDB — Quản lý thư viện bài tập mẫu.
Lưu trữ: JSON index + .npy landmarks cache.

Cấu trúc thư mục:
  models/
    exercise_db.json          ← index
    landmark_cache/library/   ← <name>.npy files
"""
import os
import json
import time
import numpy as np
from config import BASE_DIR

_DB_PATH    = os.path.join(BASE_DIR, "models", "exercise_db.json")
_LIB_DIR    = os.path.join(BASE_DIR, "models", "landmark_cache", "library")
os.makedirs(_LIB_DIR, exist_ok=True)


class ExerciseDB:
    """Singleton-friendly thư viện bài tập mẫu."""

    def __init__(self):
        self._db = self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if os.path.exists(_DB_PATH):
            with open(_DB_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save(self):
        os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
        with open(_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(self._db, f, ensure_ascii=False, indent=2)

    # ── Public API ────────────────────────────────────────────────────────────

    def register(self, name: str, video_path: str, landmarks: np.ndarray):
        """
        Đăng ký bài tập vào thư viện.
        Nếu tên đã tồn tại → ghi đè (update).
        """
        npy_path = os.path.join(_LIB_DIR, f"{name}.npy")
        np.save(npy_path, landmarks)
        self._db[name] = {
            "video_path":  video_path,
            "npy_path":    npy_path,
            "frame_count": int(landmarks.shape[0]),
            "added_date":  time.strftime("%Y-%m-%d %H:%M"),
        }
        self._save()

    def get_landmarks(self, name: str) -> np.ndarray | None:
        """Trả về landmarks (T,33,3) nếu tồn tại, None nếu không."""
        entry = self._db.get(name)
        if entry and os.path.exists(entry["npy_path"]):
            return np.load(entry["npy_path"])
        return None

    def get_video_path(self, name: str) -> str | None:
        entry = self._db.get(name)
        if entry:
            return entry.get("video_path")
        return None

    def list_names(self) -> list[str]:
        """Danh sách tên bài tập đã đăng ký, sắp xếp theo ngày thêm."""
        return sorted(self._db.keys(),
                      key=lambda n: self._db[n].get("added_date", ""),
                      reverse=True)

    def exists(self, name: str) -> bool:
        return name in self._db

    def delete(self, name: str):
        entry = self._db.pop(name, None)
        if entry:
            npy = entry.get("npy_path", "")
            if os.path.exists(npy):
                os.remove(npy)
            self._save()

    def info(self, name: str) -> dict | None:
        return self._db.get(name)


# Module-level singleton
_instance: ExerciseDB | None = None

def get_db() -> ExerciseDB:
    global _instance
    if _instance is None:
        _instance = ExerciseDB()
    return _instance
