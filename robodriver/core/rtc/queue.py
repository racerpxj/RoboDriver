from __future__ import annotations

import threading

import numpy as np


class RTCActionQueue:
    """Lockstep normalized/absolute queue adapted from official LeRobot RTC."""

    def __init__(self):
        self._lock = threading.Lock()
        self._raw = None
        self._actions = None
        self._index = 0

    def replace(self, raw: np.ndarray, actions: np.ndarray, delay: int) -> None:
        raw = np.asarray(raw, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if raw.shape != actions.shape or raw.ndim != 2:
            raise ValueError(f"raw/actions must have equal [T,A] shapes, got {raw.shape}/{actions.shape}")
        delay = max(0, min(int(delay), len(raw)))
        with self._lock:
            self._raw = raw[delay:].copy()
            self._actions = actions[delay:].copy()
            self._index = 0

    def pop(self) -> np.ndarray | None:
        with self._lock:
            if self._actions is None or self._index >= len(self._actions):
                return None
            action = self._actions[self._index].copy()
            self._index += 1
            return action

    def leftovers(self) -> np.ndarray | None:
        with self._lock:
            if self._raw is None:
                return None
            return self._raw[self._index:].copy()

    def size(self) -> int:
        with self._lock:
            return 0 if self._actions is None else len(self._actions) - self._index
