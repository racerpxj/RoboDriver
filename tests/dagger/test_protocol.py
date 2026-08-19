import unittest

import numpy as np

from robodriver.core.dagger.preprocess import make_policy_request, resize_with_pad_rgb_uint8
from robodriver.core.dagger.protocol import pack_message, unpack_message


class ProtocolTest(unittest.TestCase):
    def test_uint8_resize_and_ndarray_roundtrip(self):
        image = np.random.default_rng(7).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        chw = resize_with_pad_rgb_uint8(image)
        self.assertEqual(chw.shape, (3, 224, 224))
        self.assertEqual(chw.dtype, np.uint8)
        self.assertGreater(int(chw.max()), 1)
        decoded = unpack_message(pack_message({"image": chw}))
        np.testing.assert_array_equal(decoded["image"], chw)

    def test_request_has_exactly_three_cameras(self):
        obs = {f"follower_j{i}.pos": float(i) for i in range(14)}
        obs.update({name: np.zeros((20, 30, 3), np.uint8) for name in ("image_top_left", "image_wrist_left", "image_wrist_right")})
        request = make_policy_request(obs, tuple(f"follower_j{i}.pos" for i in range(14)), "task")
        self.assertEqual(set(request["images"]), {"cam_top_left", "cam_wrist_left", "cam_wrist_right"})
        self.assertEqual(request["state"].shape, (14,))


if __name__ == "__main__":
    unittest.main()
