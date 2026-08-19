from __future__ import annotations

import cv2
import numpy as np

CAMERAS = {
    "image_top_left": "cam_top_left",
    "image_wrist_left": "cam_wrist_left",
    "image_wrist_right": "cam_wrist_right",
}


def resize_with_pad_rgb_uint8(image: np.ndarray, size: int = 224) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB HWC uint8 image, got {image.dtype} {image.shape}")
    height, width = image.shape[:2]
    # Keep this bit-for-bit aligned with Inferencer._infer_bc.
    ratio = max(width / size, height / size)
    new_width = max(1, int(width / ratio))
    new_height = max(1, int(height / ratio))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - new_height) // 2, (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))


def make_policy_request(observation: dict, state_keys: tuple[str, ...], prompt: str) -> dict:
    state = np.asarray([observation[key] for key in state_keys], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"invalid state {state.shape}")
    images = {wire: resize_with_pad_rgb_uint8(observation[source]) for source, wire in CAMERAS.items()}
    return {"images": images, "state": state, "prompt": prompt}
