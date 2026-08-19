from __future__ import annotations

import logging
import json
import math
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String

from .keyboard import Keyboard
from .preprocess import CAMERAS, make_policy_request
from .protocol import OpenPiDaggerClient
from .recording import RecoveryEpisode
from .ros_io import DaggerLeaderInput, assert_exclusive_target_publishers
from .state_machine import ControlState, Mode

LOG = logging.getLogger(__name__)


@dataclass
class DaggerConfig:
    policy_url: str = "ws://127.0.0.1:8081"
    prompt: str = ""
    task_name: str = "dagger_recovery"
    output_root: Path = Path("dagger_data")
    fps: int = 30
    # Keep pre-takeover policy execution aligned with BCPolicy.ACTION_HORIZON.
    execute_steps: int = 30
    merge_on_exit: bool = True
    state_dim: int = 14
    action_dim: int = 14
    leader_follow_rate: int = 30
    leader_max_step: float = 0.03
    leader_follow_error_limit: float = 0.35
    handoff_alignment_tolerance: float = 0.20
    handoff_gripper_tolerance: float = 5.0
    handoff_centering_seconds: float = 5.0
    inference_shutdown_timeout: float = 3.0
    dry_run: bool = False
    merge_script: Path = Path("/home/lingfeng/merge_lerobot_dataset.py")


class DaggerRuntime:
    def __init__(self, robot, cfg: DaggerConfig):
        self.robot, self.cfg = robot, cfg
        self.state = ControlState()
        self.client = OpenPiDaggerClient(cfg.policy_url)
        self.leader = DaggerLeaderInput()
        self.control_pub = self.leader.create_publisher(String, "/dagger/control", 10)
        self.keyboard = Keyboard(self._key)
        # The AIO robot already spins its node on rclpy's global executor. A
        # second rclpy.spin() would reuse that executor and race its generator.
        self.leader_executor = SingleThreadedExecutor()
        self.leader_executor.add_node(self.leader)
        self.leader_spin = threading.Thread(target=self.leader_executor.spin, name="dagger-leader-spin", daemon=True)
        self.policy_thread: threading.Thread | None = None
        self.recording: RecoveryEpisode | None = None
        self.leader_center: np.ndarray | None = None
        self.follower_anchor: np.ndarray | None = None
        self.human_target: np.ndarray | None = None
        self.saved_sources: list[Path] = []
        self.episode_id = 0
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.source_root = cfg.output_root / "dagger_sources" / self.session_id
        self.merged_root = cfg.output_root / "dagger_merged" / f"{cfg.task_name}_{self.session_id}_v21"
        self.state_keys = tuple(key for key in robot.observation_features if key.startswith("follower_") and key.endswith(".pos"))
        self.action_keys = tuple(robot.action_features)
        if len(self.state_keys) != 14 or len(self.action_keys) != 14:
            raise RuntimeError(f"robot schema must be 14/14, got {len(self.state_keys)}/{len(self.action_keys)}")
        if cfg.state_dim != 14 or cfg.action_dim != 14:
            raise RuntimeError(f"DAgger only accepts state/action 14/14, got {cfg.state_dim}/{cfg.action_dim}")
        if not 1 <= cfg.execute_steps <= 50:
            raise ValueError(f"execute_steps must be in [1,50], got {cfg.execute_steps}")

    def _publish_control(self, value: str) -> None:
        msg = String(); msg.data = value
        self.control_pub.publish(msg)
        LOG.info("DAgger bridge control=%s", value)

    def _key(self, key: bytes) -> None:
        if key == b" ":
            if self.state.mode is Mode.POLICY_MIRROR:
                LOG.warning("SPACE: takeover requested; invalidating policy generation")
                self.state.request_takeover()
                self.client.close()
        elif key in (b"\r", b"\n") and self.state.mode is Mode.HUMAN_RECORDING:
            self.state.mode = Mode.SAVING
        elif key in (b"\x7f", b"\x08") and self.state.mode is Mode.HUMAN_RECORDING:
            self.state.mode = Mode.DISCARDING
        elif key == b"\x1b":
            self.state.stop.set()
            self.client.close()

    @staticmethod
    def _action_dict(keys: tuple[str, ...], vector: np.ndarray) -> dict[str, float]:
        return {key: float(value) for key, value in zip(keys, vector, strict=True)}

    def _hold(self) -> np.ndarray:
        observation = self.robot.get_observation()
        vector = np.asarray([observation[key] for key in self.state_keys], dtype=np.float32)
        if not self.cfg.dry_run:
            self.robot.send_action(self._action_dict(self.action_keys, vector))
        return vector

    def _policy_loop(self) -> None:
        generation = self.state.generation
        try:
            while self.state.may_execute_policy(generation) and not self.state.stop.is_set():
                observation = self.robot.get_observation()
                request = make_policy_request(observation, self.state_keys, self.cfg.prompt)
                actions = self.client.infer(request)
                for action in actions[: self.cfg.execute_steps]:
                    if self.state.stop.is_set() or not self.state.may_execute_policy(generation):
                        break
                    if not self.cfg.dry_run:
                        self.robot.send_action(self._action_dict(self.action_keys, action))
                    if self.state.takeover.wait(1 / self.cfg.fps):
                        break
        except Exception:
            if self.state.mode is Mode.POLICY_MIRROR and not self.state.stop.is_set():
                LOG.exception("policy loop failed")
                self.state.stop.set()

    def _begin_human(self) -> None:
        hold = self._hold()
        self.client.close()
        if self.policy_thread:
            self.policy_thread.join(self.cfg.inference_shutdown_timeout)
            if self.policy_thread.is_alive():
                raise RuntimeError("policy thread did not stop; follower remains on hold")
        self._publish_control("RELEASE_TORQUE")
        time.sleep(0.15)
        # Keep the follower fixed while the operator places the leader near the
        # middle of its comfortable travel.  At the end of the countdown the
        # leader pose becomes a new neutral point; no absolute alignment with
        # the follower is required.
        LOG.warning(
            "TAKEOVER_PENDING: follower holding; center the leader within %.1f seconds",
            self.cfg.handoff_centering_seconds,
        )
        deadline = time.monotonic() + self.cfg.handoff_centering_seconds
        last_remaining = None
        while not self.state.stop.is_set():
            if not self.cfg.dry_run:
                self.robot.send_action(self._action_dict(self.action_keys, hold))
            try:
                leader = self.leader.vector(max_age=0.5)
            except RuntimeError:
                time.sleep(1 / self.cfg.fps)
                continue
            remaining = max(0, math.ceil(deadline - time.monotonic()))
            if remaining != last_remaining:
                LOG.warning("center leader: %d", remaining)
                last_remaining = remaining
            if time.monotonic() >= deadline:
                self.leader_center = leader.copy()
                self.follower_anchor = hold.copy()
                self.human_target = hold.copy()
                LOG.info(
                    "leader neutral captured; relative arm motion is now anchored to follower hold pose"
                )
                break
            time.sleep(1 / self.cfg.fps)
        if self.state.stop.is_set():
            return
        self.state.transition(Mode.TAKEOVER_PENDING, Mode.HUMAN_RECORDING)
        observation_features = {key: value for key, value in self.robot.observation_features.items() if key in self.state_keys or key in CAMERAS}
        episode_dir = self.source_root / f"episode_{self.episode_id:06d}"
        self.recording = RecoveryEpisode(episode_dir, self.cfg.prompt, self.cfg.fps, observation_features, self.robot.action_features)
        LOG.warning("HUMAN_RECORDING started: %s", episode_dir)

    def _resume_policy(self) -> None:
        self.recording = None
        self.episode_id += 1
        self.state.takeover.clear()
        self.state.generation += 1
        self.client.connect()
        self._publish_control("MIRROR")
        self.state.mode = Mode.POLICY_MIRROR
        self.policy_thread = threading.Thread(target=self._policy_loop, name="dagger-policy", daemon=True)
        self.policy_thread.start()
        LOG.info("recovery episode closed; POLICY_MIRROR resumed")

    def _human_tick(self) -> None:
        observation = self.robot.get_observation()
        try:
            action = self.leader.vector(max_age=0.5)
        except RuntimeError:
            # Do not send or record a fabricated action when leader telemetry
            # is stale; the follower keeps its last absolute hold target.
            return
        if self.leader_center is None or self.follower_anchor is None or self.human_target is None:
            raise RuntimeError("human control anchors were not initialized")
        # The leader may report values near zero.  Treat the pose captured at
        # the end of the countdown as neutral, so motion on either side creates
        # positive or negative follower motion around the takeover pose.
        arm_indices = np.asarray([*range(6), *range(7, 13)])
        desired = self.human_target.copy()
        desired[arm_indices] = (
            self.follower_anchor[arm_indices]
            + action[arm_indices]
            - self.leader_center[arm_indices]
        )
        # Joy-Con/mobiman grippers remain absolute; only the twelve arm joints
        # use the newly captured relative neutral point.
        desired[[6, 13]] = action[[6, 13]]
        arm_step = np.clip(
            desired[arm_indices] - self.human_target[arm_indices],
            -self.cfg.leader_max_step,
            self.cfg.leader_max_step,
        )
        self.human_target[arm_indices] += arm_step
        self.human_target[[6, 13]] = desired[[6, 13]]
        action_dict = self._action_dict(self.action_keys, self.human_target)
        if not self.cfg.dry_run:
            self.robot.send_action(action_dict)
        filtered = {key: observation[key] for key in (*self.state_keys, *CAMERAS.keys())}
        assert self.recording is not None
        self.recording.add(filtered, action_dict)

    def run(self) -> Path | None:
        metadata = self.client.connect()
        LOG.info("8081 metadata: %s", metadata)
        LOG.info("images=%s dtype=uint8 range=[0,255] shape=(3,224,224)", tuple(CAMERAS.values()))
        LOG.info("state/action=14/14 source=%s merged=%s", self.source_root, self.merged_root)
        assert_exclusive_target_publishers(self.robot.get_node())
        LOG.info("/motion_target publisher check: exclusive")
        self._publish_control("MIRROR")
        self.leader_spin.start()
        self.keyboard.start()
        self.state.transition(Mode.STARTING, Mode.POLICY_MIRROR)
        self.policy_thread = threading.Thread(target=self._policy_loop, name="dagger-policy", daemon=True)
        self.policy_thread.start()
        period = 1 / self.cfg.fps
        try:
            while not self.state.stop.is_set() and self.state.mode is not Mode.COMPLETE:
                start = time.monotonic()
                if self.state.mode is Mode.TAKEOVER_PENDING:
                    self._begin_human()
                elif self.state.mode is Mode.HUMAN_RECORDING:
                    self._human_tick()
                elif self.state.mode is Mode.SAVING:
                    assert self.recording is not None
                    self.saved_sources.append(self.recording.save())
                    self._resume_policy()
                elif self.state.mode is Mode.DISCARDING:
                    assert self.recording is not None
                    self.recording.discard()
                    self._resume_policy()
                time.sleep(max(0.0, period - (time.monotonic() - start)))
        finally:
            self.client.close()
            if self.policy_thread and self.policy_thread.is_alive():
                self.policy_thread.join(self.cfg.inference_shutdown_timeout)
            self._hold()
            self._publish_control("RELEASE_TORQUE")
            if self.recording is not None and self.state.mode is Mode.HUMAN_RECORDING:
                LOG.warning("discarding unfinished recovery episode on exit")
                self.recording.discard()
            self.keyboard.close()
            self.leader_executor.shutdown(timeout_sec=1.0)
            self.leader.destroy_node()
            self.leader_spin.join(timeout=1)
        if self.cfg.merge_on_exit and self.saved_sources:
            self._merge()
            return self.merged_root
        return self.saved_sources[0] if self.saved_sources else None

    def _merge(self) -> None:
        command = [
            sys.executable, str(self.cfg.merge_script), "--sources", *map(str, self.saved_sources),
            "--output", str(self.merged_root), "--state_max_dim", "14",
            "--action_max_dim", "14", "--fps", str(self.cfg.fps),
        ]
        LOG.info("merging with Any4LeRobot logic: %s", command)
        subprocess.run(command, check=True)
        self._recompute_global_stats()
        self._validate_merged()

    def _recompute_global_stats(self) -> None:
        """Compute exact global numeric statistics from merged parquet rows."""
        import pandas as pd

        parquet_files = sorted((self.merged_root / "data").rglob("*.parquet"))
        if not parquet_files:
            raise RuntimeError("cannot compute stats: merged dataset has no parquet")
        values: dict[str, list[np.ndarray]] = {"observation.state": [], "action": []}
        for path in parquet_files:
            frame = pd.read_parquet(path, columns=list(values))
            for key in values:
                values[key].append(np.stack(frame[key].to_numpy()).astype(np.float64))
        stats = {}
        for key, chunks in values.items():
            array = np.concatenate(chunks, axis=0)
            stats[key] = {
                "min": np.min(array, axis=0).tolist(),
                "max": np.max(array, axis=0).tolist(),
                "mean": np.mean(array, axis=0).tolist(),
                "std": np.std(array, axis=0).tolist(),
                "q01": np.quantile(array, 0.01, axis=0).tolist(),
                "q99": np.quantile(array, 0.99, axis=0).tolist(),
                "count": [int(array.shape[0])],
            }
        stats_path = self.merged_root / "meta" / "stats.json"
        with stats_path.open("w") as stream:
            json.dump(stats, stream, indent=2)
        LOG.info("recomputed global stats from %d parquet files", len(parquet_files))

    def _validate_merged(self) -> None:
        info_path = self.merged_root / "meta" / "info.json"
        with info_path.open() as stream:
            info = json.load(stream)
        errors = []
        if info.get("codebase_version") != "v2.1": errors.append("codebase_version is not v2.1")
        if info.get("fps") != self.cfg.fps: errors.append(f"fps={info.get('fps')}")
        features = info.get("features", {})
        if features.get("observation.state", {}).get("shape") != [14]: errors.append("state shape is not [14]")
        if features.get("action", {}).get("shape") != [14]: errors.append("action shape is not [14]")
        camera_keys = {key for key in features if key.startswith("observation.images.")}
        expected = {f"observation.images.{key}" for key in CAMERAS}
        if camera_keys != expected: errors.append(f"camera keys={sorted(camera_keys)}")
        episodes = self.merged_root / "meta" / "episodes.jsonl"
        episode_stats = self.merged_root / "meta" / "episodes_stats.jsonl"
        stats = self.merged_root / "meta" / "stats.json"
        parquet = list((self.merged_root / "data").rglob("*.parquet"))
        videos = list((self.merged_root / "videos").rglob("*.mp4"))
        if not episodes.exists() or not episode_stats.exists() or not stats.exists(): errors.append("missing episode metadata or stats")
        if len(parquet) != info.get("total_episodes"): errors.append("parquet/episode count mismatch")
        if len(videos) != info.get("total_episodes", 0) * 3: errors.append("video count mismatch")
        if errors: raise RuntimeError("merged v2.1 validation failed: " + "; ".join(errors))
        LOG.info("merged dataset validation passed: episodes=%s frames=%s videos=%s", info.get("total_episodes"), info.get("total_frames"), len(videos))
