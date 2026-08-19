from __future__ import annotations

import math
from collections import deque

import numpy as np


class RTCAutoTuner:
    """Latency-driven RTC delay/horizon selection.

    The delay estimate follows the official LeRobot rollout implementation:
    ceil(conservative_latency / control_period).  Horizon is then clamped to
    Kinetix's valid region d <= s <= H-d.
    """

    def __init__(self, fps: float = 30.0, chunk_size: int = 50, min_horizon: int = 10,
                 safety_steps: int = 1, window: int = 100, percentile: float = 0.95):
        self.fps = float(fps)
        self.chunk_size = int(chunk_size)
        self.min_horizon = int(min_horizon)
        self.safety_steps = int(safety_steps)
        self.percentile = float(percentile)
        self.samples = deque(maxlen=window)

    def add(self, seconds: float) -> None:
        if np.isfinite(seconds) and seconds >= 0:
            self.samples.append(float(seconds))

    def parameters(self) -> tuple[int, int]:
        latency = 0.0 if not self.samples else float(np.quantile(self.samples, self.percentile))
        delay = max(0, math.ceil(latency * self.fps) + self.safety_steps)
        if 2 * delay > self.chunk_size:
            raise RuntimeError(
                f"RTC infeasible: delay={delay}, horizon={self.chunk_size}; require 2*delay <= horizon. "
                "Reduce control FPS or inference latency."
            )
        execution = max(self.min_horizon, delay)
        execution = min(execution, self.chunk_size - delay)
        return delay, execution

    def summary(self) -> dict:
        delay, execution = self.parameters()
        values = np.asarray(self.samples or [0.0], dtype=np.float64)
        return {
            "samples": len(self.samples),
            "latency_mean_ms": float(values.mean() * 1000),
            "latency_p95_ms": float(np.quantile(values, 0.95) * 1000),
            "latency_max_ms": float(values.max() * 1000),
            "inference_delay_steps": delay,
            "execution_horizon": execution,
        }
