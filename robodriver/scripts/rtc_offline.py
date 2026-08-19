#!/usr/bin/env python3
"""Offline-only RTC protocol, latency auto-tuning, and queue smoke test."""

import argparse
import json
import time

import numpy as np

from robodriver.core.rtc import RTCAutoTuner, RTCPolicyClient, RTCActionQueue


def observation(prompt: str) -> dict:
    # Synthetic uint8 RGB CHW observations: no robot topics or commands involved.
    image = np.zeros((3, 224, 224), dtype=np.uint8)
    image[0, 32:192, 32:192] = 180
    return {
        "images": {"cam_top_left": image, "cam_wrist_left": image, "cam_wrist_right": image},
        "state": np.zeros(14, dtype=np.float32),
        "prompt": prompt,
        "seed": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:18082")
    parser.add_argument("--prompt", default="pick the cube")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--min-horizon", type=int, default=10)
    parser.add_argument("--consume-between-rounds", type=int, default=8)
    args = parser.parse_args()

    client, queue = RTCPolicyClient(args.url), RTCActionQueue()
    tuner = RTCAutoTuner(fps=args.fps, min_horizon=args.min_horizon)
    try:
        print("metadata", json.dumps(client.connect(), ensure_ascii=False, default=str))
        for index in range(args.rounds):
            delay, horizon = tuner.parameters()
            previous = queue.leftovers()
            result, latency = client.infer(observation(args.prompt), previous, delay, horizon)
            tuner.add(latency)
            real_delay, _ = tuner.parameters()
            queue.replace(result["rtc_model_actions"], result["actions"], real_delay)
            consumed = 0
            for _ in range(args.consume_between_rounds):
                if queue.pop() is None:
                    break
                consumed += 1
                time.sleep(0.001)  # accelerated offline clock; never publishes to a robot
            print(json.dumps({"round": index, "latency_ms": latency * 1000, "consumed": consumed,
                              "queue_left": queue.size(), **tuner.summary()}, ensure_ascii=False))
    finally:
        client.close()


if __name__ == "__main__":
    main()
