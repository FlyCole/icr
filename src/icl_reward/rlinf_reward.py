"""A frozen RLinf reward model backed by a separate Robometer HTTP service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel

from .http import ProgressSample, RobometerClient, sample_prefix_history, validate_frames


@dataclass
class _Episode:
    task: str
    frames: list[np.ndarray]
    progress: float | None
    chunk_index: int = 0
    context_object_key: str | None = None
    context_demo_sha256: str | None = None


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class RobometerHTTPRewardModel(BaseRewardModel):
    """Return one reward per action chunk, placed in its final action slot.

    Required observation metadata: ``reward_env_id``, ``reward_episode_start``,
    ``reward_valid``, and ``reward_initial_observation``. The environment worker
    owns reset detection and supplies the true pre-reset terminal observation.
    Histories are keyed by stable environment IDs rather than batch positions.
    ``single_stage`` returns scale * (simulator_success - lambda * (1 - progress)),
    where ``progress_penalty_weight`` controls lambda (default 0.1). It requires
    real post-action frames and explicit simulator success metadata.
    Histories are uniformly subsampled to at most ``max_frames`` per request.
    ``progress_delta`` computes scale * (p(current prefix) - p(previous prefix));
    the initial baseline is scored from the reset frame alone. ``progress``
    returns scale * p(current prefix). Success probabilities never control
    rewards or episode termination. ``progress_pbrs`` returns the native chunk
    reward plus beta * (discount * bootstrap_mask * p_after - p_before), using
    the exact SAC bootstrap metadata supplied by the environment worker.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.image_key = str(cfg.get("image_key", "main_images"))
        self.num_action_chunks = int(cfg.get("num_action_chunks", 50))
        self.max_frames = int(cfg.get("max_frames", 8))
        self.reward_mode = str(cfg.get("reward_mode", "single_stage"))
        self.reward_scale = float(cfg.get("reward_scale", 1.0))
        pbrs_beta = cfg.get("pbrs_beta", 0.3)
        try:
            self.pbrs_beta = float(pbrs_beta)
        except (TypeError, ValueError) as exc:
            raise ValueError("pbrs_beta must be finite and nonnegative") from exc
        if (
            isinstance(pbrs_beta, (bool, np.bool_))
            or not np.isfinite(self.pbrs_beta)
            or self.pbrs_beta < 0
        ):
            raise ValueError("pbrs_beta must be finite and nonnegative")
        penalty_weight = cfg.get("progress_penalty_weight", 0.1)
        try:
            self.progress_penalty_weight = float(penalty_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "progress_penalty_weight must be finite and nonnegative"
            ) from exc
        if (
            isinstance(penalty_weight, (bool, np.bool_))
            or not np.isfinite(self.progress_penalty_weight)
            or self.progress_penalty_weight < 0
        ):
            raise ValueError("progress_penalty_weight must be finite and nonnegative")
        self.context_match_mode = str(cfg.get("context_match_mode", "fixed"))
        if self.context_match_mode not in {"fixed", "object", "arm"}:
            raise ValueError("context_match_mode must be 'fixed', 'object' or 'arm'")
        if self.num_action_chunks < 1 or self.max_frames < 2:
            raise ValueError(
                "num_action_chunks must be positive and max_frames at least 2"
            )
        if self.reward_mode not in {"single_stage", "progress_delta", "progress", "progress_pbrs"}:
            raise ValueError(f"Unsupported Robometer reward_mode: {self.reward_mode}")
        if not np.isfinite(self.reward_scale):
            raise ValueError("reward_scale must be finite")
        if self.reward_mode == "progress_pbrs" and self.reward_scale != 1.0:
            raise ValueError("progress_pbrs requires reward_scale=1 to preserve native reward")
        self.client = RobometerClient(
            str(cfg.server_url),
            float(cfg.get("connect_timeout_s", 5.0)),
            float(cfg.get("read_timeout_s", 120.0)),
            max_request_batch_size=cfg.get("max_request_batch_size"),
            max_concurrent_requests=cfg.get("max_concurrent_requests", 1),
        )
        self._episodes: dict[int, _Episode] = {}
        self._video_info: dict[str, Any] = {}

    def close(self) -> None:
        """Drain reward HTTP workers and close their independent connections."""
        self.client.close()

    def get_video_info(self) -> dict[str, Any]:
        """Return scores from the latest successful call for video annotation."""
        return self._video_info

    def forward(self, input_data: Any, labels: Any = None) -> dict[str, Any]:
        raise NotImplementedError(
            "RobometerHTTPRewardModel provides frozen HTTP inference only"
        )

    @torch.no_grad()
    def compute_reward(self, observations: dict[str, Any]) -> torch.Tensor:
        """Score causal real transitions; post-terminal padding returns zeros."""
        self._video_info = {}
        required = (
            self.image_key,
            "task_descriptions",
            "reward_env_id",
            "reward_episode_start",
            "reward_valid",
            "reward_initial_observation",
            "dones",
        )
        if self.reward_mode in {"single_stage", "progress_pbrs"}:
            required += (
                "reward_observation_frames",
                "reward_frame_mask",
            )
        if self.reward_mode == "single_stage":
            required += ("reward_simulator_success",)
        if self.reward_mode == "progress_pbrs":
            required += ("reward_native_reward", "reward_discount", "reward_bootstrap_mask")
        if self.context_match_mode in {"object", "arm"}:
            required += ("context_object_key",)
        missing = [key for key in required if key not in observations]
        if missing:
            raise ValueError(f"Robometer reward payload is missing {missing}")
        images = validate_frames(_numpy(observations[self.image_key]))
        count = len(images)
        initial = observations["reward_initial_observation"]
        initial_images = validate_frames(_numpy(initial[self.image_key]))
        if initial_images.shape != images.shape:
            raise ValueError(
                f"Reset/current image shapes differ: {initial_images.shape}, {images.shape}"
            )
        tasks = observations["task_descriptions"]
        if len(tasks) != count:
            raise ValueError(f"Expected {count} task instructions, got {len(tasks)}")
        object_keys = [None] * count
        if self.context_match_mode in {"object", "arm"}:
            object_keys = list(observations["context_object_key"])
            if len(object_keys) != count or any(
                not isinstance(key, str) or not key.strip() for key in object_keys
            ):
                raise ValueError("Expected one nonempty context_object_key per env")
            if self.context_match_mode == "arm" and any(
                key not in {"left", "right"} for key in object_keys
            ):
                raise ValueError("Arm context_object_key must be 'left' or 'right'")
        metadata = {}
        for key in ("reward_env_id", "reward_episode_start", "reward_valid", "dones"):
            values = _numpy(observations[key]).reshape(-1)
            if len(values) != count:
                raise ValueError(
                    f"Expected {count} values for {key}, got {len(values)}"
                )
            metadata[key] = values
        ids = metadata["reward_env_id"].astype(np.int64)
        if len(set(ids.tolist())) != count:
            raise ValueError("reward_env_id must be unique within a reward batch")

        pbrs = {}
        if self.reward_mode == "progress_pbrs":
            for key in ("reward_native_reward", "reward_discount", "reward_bootstrap_mask"):
                values = _numpy(observations[key]).reshape(-1)
                if len(values) != count:
                    raise ValueError(f"Expected {count} values for {key}")
                if key == "reward_bootstrap_mask":
                    if values.dtype != bool:
                        raise ValueError("reward_bootstrap_mask must contain booleans")
                elif not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
                    raise ValueError(f"{key} must contain finite numbers")
                pbrs[key] = values
            if ((pbrs["reward_discount"] < 0) | (pbrs["reward_discount"] > 1)).any():
                raise ValueError("reward_discount must lie in [0,1]")

        dense_frames = None
        frame_mask = None
        has_frames = "reward_observation_frames" in observations
        has_mask = "reward_frame_mask" in observations
        if has_frames != has_mask:
            raise ValueError(
                "Supply both reward_observation_frames and reward_frame_mask"
            )
        if has_frames:
            dense_frames = _numpy(observations["reward_observation_frames"])
            frame_mask = _numpy(observations["reward_frame_mask"])
            if (
                dense_frames.ndim != 5
                or dense_frames.shape[0] != count
                or dense_frames.shape[2:] != images.shape[1:]
                or dense_frames.shape[1] < 1
                or dense_frames.dtype != np.uint8
            ):
                raise ValueError(
                    "reward_observation_frames must be uint8 [batch,time,height,width,3] "
                    "matching the endpoint images"
                )
            if frame_mask.shape != dense_frames.shape[:2] or frame_mask.dtype != bool:
                raise ValueError(
                    "reward_frame_mask must be bool [batch,time] matching frames"
                )
        simulator_success = np.zeros(count, dtype=bool)
        if "reward_simulator_success" in observations:
            values = _numpy(observations["reward_simulator_success"]).reshape(-1)
            if len(values) != count or values.dtype != bool:
                raise ValueError(
                    "reward_simulator_success must contain one boolean per env"
                )
            simulator_success = values.astype(bool)
            if (
                self.reward_mode == "single_stage"
                and (simulator_success & ~metadata["dones"].astype(bool)).any()
            ):
                raise ValueError(
                    "Simulator success must coincide with a terminal transition"
                )

        samples: list[ProgressSample] = []
        pending = []
        rewards = torch.zeros((count, self.num_action_chunks), dtype=torch.float32)
        video_info = {
            name: torch.full((count,), float("nan"), dtype=torch.float32)
            for name in (
                "previous_progress",
                "progress",
                "delta",
                "reward",
                "base_reward",
                "progress_penalty_weight",
            )
        }
        video_info.update(
            valid=torch.from_numpy(metadata["reward_valid"].astype(bool)),
            episode_start=torch.from_numpy(
                metadata["reward_episode_start"].astype(bool)
            ),
            done=torch.from_numpy(metadata["dones"].astype(bool)),
            env_id=torch.from_numpy(ids.copy()),
            chunk_index=torch.zeros(count, dtype=torch.int64),
            simulator_success=torch.from_numpy(simulator_success.copy()),
            frame_count=torch.zeros(count, dtype=torch.int64),
            history_frame_count=torch.zeros(count, dtype=torch.int64),
        )
        if self.context_match_mode in {"object", "arm"}:
            video_info.update(
                context_object_key=object_keys.copy(),
                context_demo_sha256=[None] * count,
            )
        if self.reward_mode == "progress_pbrs":
            video_info.update(
                reward_mode=[self.reward_mode] * count,
                bootstrap_mask=torch.from_numpy(pbrs["reward_bootstrap_mask"].copy()),
            )
            for name in ("pbrs_beta", "native_reward", "discount", "next_potential", "shaping_reward"):
                video_info[name] = torch.full((count,), float("nan"), dtype=torch.float64)
        for index, env_id_value in enumerate(ids):
            if not metadata["reward_valid"][index]:
                continue
            env_id = int(env_id_value)
            task = str(tasks[index])
            baseline_index = None
            if metadata["reward_episode_start"][index]:
                initial_keys = initial.get("context_object_key")
                if self.context_match_mode in {"object", "arm"} and (
                    initial_keys is None or initial_keys[index] != object_keys[index]
                ):
                    raise ValueError("Reset and live context object/arm identities differ")
                episode = _Episode(
                    task,
                    [initial_images[index].copy()],
                    None,
                    context_object_key=object_keys[index],
                )
                if self.reward_mode in {"progress_delta", "progress_pbrs"}:
                    baseline_index = len(samples)
                    samples.append(
                        ProgressSample(
                            np.stack(episode.frames),
                            task,
                            f"{env_id}:reset",
                            episode.context_object_key,
                        )
                    )
            else:
                episode = self._episodes.get(env_id)
                if episode is None:
                    raise ValueError(
                        f"Environment {env_id} has no episode; supply reward_episode_start=True"
                    )
                if episode.task != task:
                    raise ValueError(
                        f"Environment {env_id} task changed without an episode reset"
                    )
                if episode.context_object_key != object_keys[index]:
                    raise ValueError("Context object changed within an episode")
                episode = _Episode(
                    task,
                    list(episode.frames),
                    episode.progress,
                    episode.chunk_index,
                    episode.context_object_key,
                    episode.context_demo_sha256,
                )
            if dense_frames is None:
                real_frames = images[index : index + 1]
            else:
                real_frames = dense_frames[index, frame_mask[index]]
                if not len(real_frames):
                    raise ValueError(
                        "A valid reward transition must contain real post-action frames"
                    )
                if not np.array_equal(real_frames[-1], images[index]):
                    raise ValueError(
                        "The last valid reward frame must match the current endpoint"
                    )
            episode.frames.extend(frame.copy() for frame in real_frames)
            episode.chunk_index += 1
            endpoint_index = len(samples)
            prefix = sample_prefix_history(episode.frames, self.max_frames)
            samples.append(
                ProgressSample(
                    prefix,
                    task,
                    f"{env_id}:chunk:{episode.chunk_index}",
                    episode.context_object_key,
                )
            )
            pending.append((index, env_id, episode, baseline_index, endpoint_index))

        # Commit history only after every equal-shape HTTP batch succeeds.
        predictions = self.client.predict(samples)
        if self.context_match_mode in {"object", "arm"}:
            # Validate the whole batch before committing any environment's
            # history. An arm's reset and endpoint must use the same reference.
            for _, _, episode, baseline_index, endpoint_index in pending:
                prediction = predictions[endpoint_index]
                if prediction.context_object_key != episode.context_object_key:
                    raise ValueError("ICON returned a different context object/arm")
                if self.context_match_mode == "arm":
                    demo_sha = prediction.context_demo_sha256
                    if not isinstance(demo_sha, str) or not demo_sha:
                        raise ValueError("Arm-matched ICON must confirm its demo hash")
                    previous_sha = (
                        predictions[baseline_index].context_demo_sha256
                        if baseline_index is not None else episode.context_demo_sha256
                    )
                    if (
                        (baseline_index is not None or previous_sha is not None)
                        and previous_sha != demo_sha
                    ):
                        raise ValueError("Arm context demonstration changed within an episode")
                    episode.context_demo_sha256 = demo_sha
        for index, env_id, episode, baseline_index, endpoint_index in pending:
            if baseline_index is not None:
                baseline = predictions[baseline_index].endpoint
            else:
                baseline = (
                    float("nan") if episode.progress is None else episode.progress
                )
            endpoint = predictions[endpoint_index].endpoint
            if self.context_match_mode in {"object", "arm"}:
                prediction = predictions[endpoint_index]
                video_info["context_demo_sha256"][index] = (
                    prediction.context_demo_sha256
                )
            base_reward = 0.0
            if self.reward_mode == "single_stage":
                success = float(simulator_success[index])
                base_reward = success - self.progress_penalty_weight
                value = success - self.progress_penalty_weight * (1.0 - endpoint)
                video_info["progress_penalty_weight"][index] = (
                    self.progress_penalty_weight
                )
            elif self.reward_mode == "progress_delta":
                value = endpoint - baseline
            elif self.reward_mode == "progress_pbrs":
                native_reward = float(pbrs["reward_native_reward"][index])
                discount = float(pbrs["reward_discount"][index])
                bootstrap = bool(pbrs["reward_bootstrap_mask"][index])
                next_potential = endpoint if bootstrap else 0.0
                shaping_reward = self.pbrs_beta * (discount * next_potential - baseline)
                value = native_reward + shaping_reward
                base_reward = native_reward
                for key, scalar in (
                    ("pbrs_beta", self.pbrs_beta), ("native_reward", native_reward),
                    ("discount", discount), ("next_potential", next_potential),
                    ("shaping_reward", shaping_reward),
                ):
                    video_info[key][index] = scalar
            else:
                value = endpoint
            rewards[index, -1] = self.reward_scale * value
            previous_progress = baseline
            video_info["previous_progress"][index] = previous_progress
            video_info["progress"][index] = endpoint
            video_info["delta"][index] = endpoint - previous_progress
            video_info["reward"][index] = rewards[index, -1]
            video_info["base_reward"][index] = base_reward
            video_info["chunk_index"][index] = episode.chunk_index
            video_info["frame_count"][index] = min(len(episode.frames), self.max_frames)
            video_info["history_frame_count"][index] = len(episode.frames)
            episode.progress = endpoint
            if metadata["dones"][index]:
                self._episodes.pop(env_id, None)
            else:
                self._episodes[env_id] = episode
        self._video_info = video_info
        return rewards
