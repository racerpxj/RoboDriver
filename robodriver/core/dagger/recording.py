from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import build_dataset_frame, combine_feature_dicts
from lerobot.processor import make_default_processors
from lerobot.utils.constants import ACTION, OBS_STR

from robodriver.dataset.dorobot_dataset import DoRobotDataset


class _RecordingRobot:
    robot_type = "galaxealite-aio-ros2-dagger"
    microphones = {}
    use_videos = True

    def __init__(self, observation_features: dict, action_features: dict):
        self.observation_features = observation_features
        self.action_features = action_features
        self.cameras = {key: SimpleNamespace() for key, value in observation_features.items() if isinstance(value, tuple)}


class RecoveryEpisode:
    """One source directory containing exactly one v2.1 expert episode."""

    def __init__(self, root: Path, prompt: str, fps: int, observation_features: dict, action_features: dict):
        self.root, self.prompt, self.fps = root, prompt, fps
        recording_robot = _RecordingRobot(observation_features, action_features)
        action_processor, _, observation_processor = make_default_processors()
        features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(pipeline=action_processor, initial_features=create_initial_features(action=action_features), use_videos=True),
            aggregate_pipeline_dataset_features(pipeline=observation_processor, initial_features=create_initial_features(observation=observation_features), use_videos=True),
        )
        self.dataset = DoRobotDataset.create(
            repo_id=root.name,
            fps=fps,
            root=root,
            robot=recording_robot,
            features=features,
            use_videos=True,
            use_audios=False,
            image_writer_processes=0,
            image_writer_threads=max(1, 4 * len(recording_robot.cameras)),
        )
        self.frames = 0

    def add(self, observation: dict, action: dict) -> None:
        observation_frame = build_dataset_frame(self.dataset.features, observation, prefix=OBS_STR)
        action_frame = build_dataset_frame(self.dataset.features, action, prefix=ACTION)
        self.dataset.add_frame({**observation_frame, **action_frame, "task": self.prompt})
        self.frames += 1

    def save(self) -> Path:
        if self.frames == 0:
            raise RuntimeError("refusing to save an empty recovery episode")
        self.dataset.save_episode()
        return self.root

    def discard(self) -> None:
        self.dataset.clear_episode_buffer()
        self.dataset.stop_image_writer()
        shutil.rmtree(self.root, ignore_errors=True)
