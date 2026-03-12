"""
PoseDetector 全域單例管理器
確保相同 model_size 的 PoseDetector 在整個程序生命週期內只初始化一次，
避免重複載入 YOLO Pose 模型浪費 GPU/記憶體。
"""
import threading
from typing import Optional

_lock = threading.Lock()
_cache: dict = {}   # model_size -> PoseDetector instance


def get_pose_detector(model_size: str = 'l'):
    """
    取得或建立指定大小的 PoseDetector 單例。

    Args:
        model_size: YOLO Pose 模型大小 ('n', 's', 'm', 'l', 'x')

    Returns:
        PoseDetector 實例，若模組不可用則回傳 None。
    """
    with _lock:
        if model_size not in _cache:
            try:
                from pose_detector import PoseDetector
                _cache[model_size] = PoseDetector(model_size=model_size)
                print(f"✅ PoseDetector singleton 初始化完成 (size={model_size})")
            except Exception as e:
                print(f"⚠️ PoseDetector (size={model_size}) 初始化失敗: {e}")
                _cache[model_size] = None   # 快取 None，避免重複嘗試
        return _cache[model_size]


def is_available(model_size: str = 'l') -> bool:
    """確認指定大小的 PoseDetector 是否可用（不觸發初始化）。"""
    with _lock:
        instance = _cache.get(model_size)
        return instance is not None
