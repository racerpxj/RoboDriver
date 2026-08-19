from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from robodriver.core.dagger.preprocess import make_policy_request
from robodriver.core.dagger.keyboard import Keyboard

from .autotune import RTCAutoTuner
from .protocol import RTCPolicyClient
from .queue import RTCActionQueue


LOG = logging.getLogger(__name__)
ARM_INDICES = np.asarray([*range(6), *range(7, 13)])
GRIPPER_INDICES = np.asarray([6, 13])


@dataclass
class RTCLiveConfig:
    url: str = "ws://127.0.0.1:18082"
    prompt: str = "pick the cube"
    fps: float = 10.0
    chunk_size: int = 50
    min_horizon: int = 10
    safety_steps: int = 1
    latency_percentile: float = 0.95
    startup_timeout: float = 120.0
    max_arm_step: float = 0.03
    max_gripper_step: float = 4.0
    dry_run: bool = True


class RTCLiveRuntime:
    """Independent asynchronous RTC rollout for the Galaxea 14-DoF robot.

    The inference worker is the only websocket owner.  The calling thread is
    the only robot command publisher, so a slow inference cannot stall the
    control clock or publish an action behind the safety checks.
    """

    def __init__(self, robot, cfg: RTCLiveConfig):
        self.robot, self.cfg = robot, cfg
        self.client = RTCPolicyClient(cfg.url, timeout=cfg.startup_timeout)
        self.queue = RTCActionQueue()
        self.tuner = RTCAutoTuner(
            fps=cfg.fps,
            chunk_size=cfg.chunk_size,
            min_horizon=cfg.min_horizon,
            safety_steps=cfg.safety_steps,
            percentile=cfg.latency_percentile,
        )
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.replan = threading.Event()
        self.failed = threading.Event()
        self.error: BaseException | None = None
        self.worker: threading.Thread | None = None
        self.keyboard = Keyboard(self._key)
        self.action_keys = tuple(robot.action_features)
        # A deployed AIO config may expose three torso joints in addition to
        # the 14 trained arm/gripper dimensions.  Derive each state key from
        # the verified action ordering instead of collecting every follower
        # feature, which would silently produce a 17-D state.
        self.state_keys = tuple(
            key.replace("leader_", "follower_", 1)
            for key in self.action_keys
        )
        missing_state_keys = [key for key in self.state_keys if key not in robot.observation_features]
        if missing_state_keys:
            raise RuntimeError(f"RTC follower state keys missing from robot schema: {missing_state_keys}")
        if len(self.state_keys) != 14 or len(self.action_keys) != 14:
            raise RuntimeError(
                f"RTC requires state/action 14/14, got "
                f"{len(self.state_keys)}/{len(self.action_keys)}"
            )
        if cfg.fps <= 0 or not 1 <= cfg.min_horizon <= cfg.chunk_size:
            raise ValueError("fps must be positive and horizon must be inside the chunk")

    def _key(self, key: bytes) -> None:
        if key in (b" ", b"\x1b"):
            LOG.warning("emergency stop requested from keyboard")
            self.stop.set()
            self.replan.set()
            self.client.close()

    @staticmethod
    def _validate_metadata(metadata: dict) -> None:
        expected = {
            "rtc_supported": True,
            "state_dim": 14,
            "action_dim": 14,
            "n_action_steps": 50,
            "image_dtype": "uint8",
            "image_range": "[0,255]",
            "client_divide_by_255": False,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise RuntimeError(f"RTC server metadata mismatch: {mismatches}")

    def _state(self, observation: dict | None = None) -> np.ndarray:
        if observation is None:
            observation = self.robot.get_observation()
        state = np.asarray([observation[key] for key in self.state_keys], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise RuntimeError(f"invalid follower state: shape={state.shape}")
        return state

    def _action_dict(self, action: np.ndarray) -> dict[str, np.float32]:
        # The installed Galaxea AIO plugin calls `.item()` on every value,
        # while newer copies also accept Python floats.  NumPy scalars support
        # both paths and preserve the intended float32 command precision.
        return {
            key: np.float32(value)
            for key, value in zip(self.action_keys, action, strict=True)
        }

    def _hold(self) -> None:
        try:
            state = self._state()
            if not self.cfg.dry_run:
                self.robot.send_action(self._action_dict(state))
            LOG.warning("follower hold sent%s", " (dry-run only)" if self.cfg.dry_run else "")
        except Exception:
            LOG.exception("failed to send final follower hold")

    def _limit(self, action: np.ndarray, previous: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise RuntimeError(f"invalid policy action: shape={action.shape}")
        result = action.copy()
        if np.isfinite(self.cfg.max_arm_step):
            result[ARM_INDICES] = previous[ARM_INDICES] + np.clip(
                result[ARM_INDICES] - previous[ARM_INDICES],
                -self.cfg.max_arm_step,
                self.cfg.max_arm_step,
            )
        if np.isfinite(self.cfg.max_gripper_step):
            result[GRIPPER_INDICES] = previous[GRIPPER_INDICES] + np.clip(
                result[GRIPPER_INDICES] - previous[GRIPPER_INDICES],
                -self.cfg.max_gripper_step,
                self.cfg.max_gripper_step,
            )
        return result

    def _inference_loop(self) -> None:
        first = True
        try:
            metadata = self.client.connect()
            self._validate_metadata(metadata)
            LOG.info("RTC server metadata: %s", metadata)
            while not self.stop.is_set():
                if not first:
                    self.replan.wait()
                    self.replan.clear()
                    if self.stop.is_set():
                        break
                observation = self.robot.get_observation()
                request = make_policy_request(observation, self.state_keys, self.cfg.prompt)
                delay, horizon = (0, self.cfg.min_horizon) if first else self.tuner.parameters()
                leftovers = None if first else self.queue.leftovers()
                result, latency = self.client.infer(request, leftovers, delay, horizon)
                actions = np.asarray(result["actions"], dtype=np.float32)
                raw = np.asarray(result["rtc_model_actions"], dtype=np.float32)
                if actions.shape != (self.cfg.chunk_size, 14) or raw.shape != actions.shape:
                    raise RuntimeError(f"bad RTC response shapes: {raw.shape}/{actions.shape}")
                self.tuner.add(latency)
                # Drop exactly the delay that the server used to construct this
                # response.  The just-measured latency only affects the *next*
                # request; using it here would desynchronize blending/queueing.
                self.queue.replace(raw, actions, 0 if first else delay)
                first = False
                self.ready.set()
                LOG.info(
                    "RTC infer roundtrip=%.1fms queue=%d server=%s tuning=%s",
                    latency * 1000,
                    self.queue.size(),
                    result.get("server_timing"),
                    self.tuner.summary(),
                )
        except BaseException as exc:
            if not self.stop.is_set():
                self.error = exc
                self.failed.set()
                self.stop.set()
                LOG.exception("RTC inference worker failed")
        finally:
            self.ready.set()
            self.client.close()

    def run(self) -> None:
        LOG.warning(
            "RTC LIVE starting: url=%s prompt=%r fps=%.1f dry_run=%s; SPACE/ESC stops",
            self.cfg.url, self.cfg.prompt, self.cfg.fps, self.cfg.dry_run,
        )
        self.keyboard.start()
        self.worker = threading.Thread(target=self._inference_loop, name="rtc-inference", daemon=True)
        self.worker.start()
        try:
            if not self.ready.wait(self.cfg.startup_timeout):
                raise TimeoutError("timed out waiting for the first RTC action chunk")
            if self.error is not None:
                raise RuntimeError("RTC failed before control started") from self.error
            previous = self._state()
            period = 1.0 / self.cfg.fps
            executed_since_replan = 0
            underruns = 0
            while not self.stop.is_set():
                started = time.monotonic()
                action = self.queue.pop()
                if action is None:
                    underruns += 1
                    LOG.error("RTC queue underrun #%d; holding last command", underruns)
                    action = previous
                    self.replan.set()
                else:
                    underruns = 0
                    action = self._limit(action, previous)
                    previous = action
                    if not self.cfg.dry_run:
                        self.robot.send_action(self._action_dict(action))
                    executed_since_replan += 1
                    _, horizon = self.tuner.parameters()
                    if executed_since_replan >= horizon:
                        executed_since_replan = 0
                        self.replan.set()
                if self.failed.is_set():
                    raise RuntimeError("RTC inference worker failed") from self.error
                elapsed = time.monotonic() - started
                if elapsed > period:
                    LOG.warning("control deadline miss: %.1fms > %.1fms", elapsed * 1000, period * 1000)
                self.stop.wait(max(0.0, period - elapsed))
        finally:
            self.stop.set()
            self.replan.set()
            self.client.close()
            self._hold()
            if self.worker is not None:
                self.worker.join(timeout=3.0)
            self.keyboard.close()
            LOG.warning("RTC LIVE stopped")
