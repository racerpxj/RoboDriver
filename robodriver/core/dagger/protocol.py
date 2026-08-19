from __future__ import annotations

import logging
import threading
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client

LOG = logging.getLogger(__name__)


def _encode_ndarray(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"cannot msgpack {type(value)!r}")
    array = np.ascontiguousarray(value)
    return {
        "__ndarray__": True,
        "dtype": array.dtype.str,
        "shape": array.shape,
        "data": array.tobytes(),
    }


def _decode_ndarray(value: dict[str, Any]) -> Any:
    marker = value.get("__ndarray__", value.get(b"__ndarray__"))
    if not marker:
        return value
    dtype = value.get("dtype", value.get(b"dtype"))
    shape = value.get("shape", value.get(b"shape"))
    data = value.get("data", value.get(b"data"))
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(tuple(shape)).copy()


def pack_message(value: Any) -> bytes:
    return msgpack.packb(value, default=_encode_ndarray, use_bin_type=True)


def unpack_message(value: bytes) -> Any:
    return msgpack.unpackb(value, object_hook=_decode_ndarray, raw=False)


class OpenPiDaggerClient:
    """Cancelable, single-flight client for the robot's new3rgb protocol."""

    def __init__(self, url: str, timeout: float = 30.0):
        self.url = url
        self.timeout = timeout
        self._ws = None
        self._lock = threading.Lock()
        self.metadata: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        with self._lock:
            if self._ws is not None:
                return self.metadata
            self._ws = websockets.sync.client.connect(
                self.url, compression=None, max_size=None, open_timeout=self.timeout
            )
            raw = self._ws.recv(timeout=self.timeout)
            if not isinstance(raw, bytes):
                raise RuntimeError(f"metadata must be bytes, got {type(raw).__name__}")
            self.metadata = unpack_message(raw)
            self._validate_metadata(self.metadata)
            return self.metadata

    @staticmethod
    def _validate_metadata(meta: dict[str, Any]) -> None:
        required = {
            "image_dtype": "uint8",
            "image_range": "[0,255]",
            "client_divide_by_255": False,
            "state_dim": 14,
            "action_dim": 14,
            "n_action_steps": 50,
        }
        errors = [f"{key}: expected {want!r}, got {meta.get(key)!r}" for key, want in required.items() if meta.get(key) != want]
        if errors:
            raise RuntimeError("8081 metadata is unsafe for DAgger: " + "; ".join(errors))

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        ws = self._ws
        if ws is None:
            raise RuntimeError("policy client is not connected")
        ws.send(pack_message(request))
        raw = ws.recv(timeout=self.timeout)
        if isinstance(raw, str):
            raise RuntimeError(f"policy server error: {raw}")
        result = unpack_message(raw)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(f"policy server error: {result['error']}")
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (50, 14):
            raise RuntimeError(f"expected actions (50,14), got {actions.shape}")
        if not np.isfinite(actions).all():
            raise RuntimeError("policy returned NaN or Inf")
        return actions

    def close(self) -> None:
        # close() is intentionally callable from the keyboard thread; it interrupts recv().
        with self._lock:
            ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                LOG.exception("closing policy websocket failed")
