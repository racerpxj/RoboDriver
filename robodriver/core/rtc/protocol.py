from __future__ import annotations

import time
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client


def _encode(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        raise TypeError(type(value))
    value = np.ascontiguousarray(value)
    return {"__ndarray__": True, "dtype": value.dtype.str, "shape": value.shape, "data": value.tobytes()}


def _decode(value: dict[str, Any]) -> Any:
    if not value.get("__ndarray__", value.get(b"__ndarray__")):
        return value
    dtype = value.get("dtype", value.get(b"dtype"))
    shape = value.get("shape", value.get(b"shape"))
    data = value.get("data", value.get(b"data"))
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()


def pack(value: Any) -> bytes:
    return msgpack.packb(value, default=_encode, use_bin_type=True)


def unpack(value: bytes) -> Any:
    return msgpack.unpackb(value, object_hook=_decode, raw=False)


class RTCPolicyClient:
    def __init__(self, url: str, timeout: float = 120.0):
        self.url, self.timeout = url, timeout
        self.ws = None
        self.metadata = {}

    def connect(self) -> dict:
        self.ws = websockets.sync.client.connect(self.url, compression=None, max_size=None,
                                                  open_timeout=self.timeout)
        self.metadata = unpack(self.ws.recv(timeout=self.timeout))
        if not self.metadata.get("rtc_supported"):
            raise RuntimeError(f"server {self.url} does not advertise rtc_supported=true")
        return self.metadata

    def infer(self, observation: dict, leftovers: np.ndarray | None,
              delay: int, execution_horizon: int) -> tuple[dict, float]:
        request = dict(observation)
        request["rtc"] = {
            "prev_chunk_left_over": leftovers,
            "inference_delay": int(delay),
            "execution_horizon": int(execution_horizon),
        }
        started = time.perf_counter()
        self.ws.send(pack(request))
        response = unpack(self.ws.recv(timeout=self.timeout))
        elapsed = time.perf_counter() - started
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response, elapsed

    def close(self):
        if self.ws is not None:
            self.ws.close()
            self.ws = None
