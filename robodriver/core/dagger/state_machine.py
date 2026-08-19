from __future__ import annotations

import threading
from enum import Enum, auto


class Mode(Enum):
    STARTING = auto()
    POLICY_MIRROR = auto()
    TAKEOVER_PENDING = auto()
    HUMAN_RECORDING = auto()
    SAVING = auto()
    DISCARDING = auto()
    COMPLETE = auto()


class ControlState:
    def __init__(self):
        self._lock = threading.RLock()
        self.mode = Mode.STARTING
        self.generation = 0
        self.takeover = threading.Event()
        self.stop = threading.Event()

    def transition(self, expected: Mode, target: Mode) -> None:
        with self._lock:
            if self.mode is not expected:
                raise RuntimeError(f"invalid transition {self.mode.name} -> {target.name}")
            self.mode = target

    def request_takeover(self) -> int:
        with self._lock:
            if self.mode is Mode.POLICY_MIRROR:
                self.mode = Mode.TAKEOVER_PENDING
                self.generation += 1
                self.takeover.set()
            return self.generation

    def may_execute_policy(self, generation: int) -> bool:
        with self._lock:
            return self.mode is Mode.POLICY_MIRROR and generation == self.generation
