"""The multipart NumPy contract of Robometer's ``/evaluate_batch_npy`` API."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import threading
from typing import Any, cast

import numpy as np
import requests


@dataclass(frozen=True)
class ProgressSample:
    """An RGB episode prefix and its natural-language task instruction."""

    frames: np.ndarray
    task: str
    sample_id: str
    context_object_key: str | None = None


@dataclass(frozen=True)
class ProgressPrediction:
    """Per-frame scores returned by the reward service."""

    progress: np.ndarray
    success: np.ndarray | None = None
    context_object_key: str | None = None
    context_demo_sha256: str | None = None

    @property
    def endpoint(self) -> float:
        return float(self.progress[-1])


def validate_frames(frames: np.ndarray) -> np.ndarray:
    """Require RGB uint8 THWC, avoiding silent RGB/range conversions."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape) < 1:
        raise ValueError(f"Expected nonempty RGB frames [T,H,W,3], got {frames.shape}")
    if frames.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB frames, got {frames.dtype}")
    return np.ascontiguousarray(frames)


def sample_prefix(frames: np.ndarray, max_frames: int) -> np.ndarray:
    """Subsample a causal prefix while retaining its initial and latest frames."""
    frames = validate_frames(frames)
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2 to retain both endpoints")
    if len(frames) <= max_frames:
        return frames
    return frames[np.linspace(0, len(frames) - 1, max_frames, dtype=int)]


def sample_prefix_history(frames: Sequence[np.ndarray], max_frames: int) -> np.ndarray:
    """Sample an already validated RGB history before copying its frame pixels.

    The reward model stores same-shaped uint8 RGB frames after validating each
    incoming chunk. Select exactly the indices used by :func:`sample_prefix`,
    then stack only those frames, rather than materializing the growing history.
    The returned contiguous array owns its data, including short prefixes.
    """
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2 to retain both endpoints")
    count = len(frames)
    if not count:
        raise ValueError("Expected a nonempty RGB frame history")
    indices = (
        range(count)
        if count <= max_frames
        else np.linspace(0, count - 1, max_frames, dtype=int)
    )
    return validate_frames(np.stack([frames[index] for index in indices]))


class RobometerClient:
    """Bounded HTTP calls with strict result validation and no reward fallback."""

    def __init__(
        self,
        server_url: str,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 120.0,
        max_request_batch_size: int | None = None,
        max_concurrent_requests: int = 1,
    ) -> None:
        if not server_url.startswith(("http://", "https://")):
            raise ValueError("server_url must start with http:// or https://")
        if connect_timeout_s <= 0 or read_timeout_s <= 0:
            raise ValueError("HTTP connect/read timeouts must be positive")
        if max_request_batch_size is not None and (
            type(max_request_batch_size) is not int or max_request_batch_size < 1
        ):
            raise ValueError("max_request_batch_size must be a positive integer or None")
        if type(max_concurrent_requests) is not int or max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be a positive integer")
        self.url = server_url.rstrip("/") + "/evaluate_batch_npy"
        self.timeout = (connect_timeout_s, read_timeout_s)
        self.max_request_batch_size = max_request_batch_size
        self.max_concurrent_requests = max_concurrent_requests
        self.session = requests.Session()
        self._predict_lock = threading.RLock()
        self._worker_state = threading.local()
        self._worker_sessions: list[requests.Session] = []
        self._sessions_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False

    def close(self) -> None:
        # A concurrent predict must finish/drain before any of its Sessions are
        # closed. Repeated close is harmless, and a closed client cannot reopen.
        with self._predict_lock:
            if self._closed:
                return
            self._closed = True
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            for session in self._worker_sessions:
                session.close()
            self._worker_sessions.clear()
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _initialize_worker(self) -> None:
        session = requests.Session()
        with self._sessions_lock:
            self._worker_sessions.append(session)
        self._worker_state.session = session

    def predict(self, samples: list[ProgressSample]) -> list[ProgressPrediction]:
        """Score real prefixes in equal-shape batches, preserving sample order.

        Robometer stacks its per-frame prediction heads, so different frame
        counts must use separate requests rather than synthetic padded frames.
        An optional request limit bounds GPU inference batches independently
        of simulator concurrency, without changing any episode's frames.
        """
        with self._predict_lock:
            if self._closed:
                raise RuntimeError("Robometer client is closed")
            return self._predict(samples)

    def _predict(self, samples: list[ProgressSample]) -> list[ProgressPrediction]:
        if not samples:
            return []
        groups: dict[tuple[int, ...], list[tuple[int, ProgressSample]]] = {}
        # Validate the entire call before any request is submitted. A late
        # malformed sample must not cause partial network work/history updates.
        for index, sample in enumerate(samples):
            frames = validate_frames(sample.frames)
            if not isinstance(sample.task, str) or not sample.task.strip():
                raise ValueError("Robometer requires a nonempty task instruction")
            if not isinstance(sample.sample_id, str):
                raise ValueError("Robometer sample_id must be a string")
            if sample.context_object_key is not None and (
                not isinstance(sample.context_object_key, str) or not sample.context_object_key.strip()
            ):
                raise ValueError("Robometer context_object_key must be a nonempty string or None")
            groups.setdefault(frames.shape, []).append((index, sample))
        predictions: list[ProgressPrediction | None] = [None] * len(samples)
        batches = []
        for group in groups.values():
            limit = self.max_request_batch_size or len(group)
            for start in range(0, len(group), limit):
                batches.append(group[start : start + limit])
        if self.max_concurrent_requests == 1:
            # Preserve the historical direct _predict_batch call (including
            # tests/custom callers that replace it) and the main Session.
            for request in batches:
                batch = self._predict_batch([sample for _, sample in request])
                for (index, _), prediction in zip(request, batch, strict=True):
                    predictions[index] = prediction
        else:
            self._predict_concurrently(batches, predictions)
        return cast(list[ProgressPrediction], predictions)

    def _predict_concurrently(self, batches, predictions) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_concurrent_requests,
                thread_name_prefix=f"robometer-http-{id(self):x}",
                initializer=self._initialize_worker,
            )
        iterator = iter(enumerate(batches))
        pending = {}

        def submit_one():
            try:
                number, request = next(iterator)
            except StopIteration:
                return False
            future = self._executor.submit(self._predict_batch, [sample for _, sample in request])
            pending[future] = (number, request)
            return True

        try:
            for _ in range(min(self.max_concurrent_requests, len(batches))):
                submit_one()
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Do not refill until every completed result has been checked;
                # a failure in this group must stop further submissions.
                for future in sorted(completed, key=lambda f: pending[f][0]):
                    _, request = pending.pop(future)
                    batch = future.result()
                    for (index, _), prediction in zip(request, batch, strict=True):
                        predictions[index] = prediction
                while len(pending) < self.max_concurrent_requests and submit_one():
                    pass
        except BaseException:
            # Requests already in flight cannot be cancelled safely. Drain them
            # before raising, so the next reward call has no leftover workers
            # touching its transport or episode state. Unstarted work is dropped.
            for future in pending:
                future.cancel()
            if pending:
                wait(pending)
            raise

    def _predict_batch(self, samples: list[ProgressSample]) -> list[ProgressPrediction]:
        files: dict[str, tuple[str, bytes, str]] = {}
        data: dict[str, str] = {"use_frame_steps": "false"}
        for index, sample in enumerate(samples):
            frames = validate_frames(sample.frames)
            if not sample.task.strip():
                raise ValueError("Robometer requires a nonempty task instruction")
            file_key = f"sample_{index}_trajectory_frames"
            buffer = io.BytesIO()
            np.save(buffer, frames, allow_pickle=False)
            files[file_key] = (
                file_key + ".npy",
                buffer.getvalue(),
                "application/octet-stream",
            )
            data[f"sample_{index}"] = json.dumps(
                {
                    "sample_type": "progress",
                    "trajectory": {
                        "frames": {"__numpy_file__": file_key},
                        "frames_shape": list(frames.shape),
                        "task": sample.task,
                        "id": sample.sample_id,
                        "metadata": {
                            "subsequence_length": len(frames),
                            **(
                                {"context_object_key": sample.context_object_key}
                                if sample.context_object_key is not None
                                else {}
                            ),
                        },
                        "video_embeddings": None,
                    },
                }
            )
        try:
            session = getattr(self._worker_state, "session", self.session)
            response = session.post(
                self.url, data=data, files=files, timeout=self.timeout
            )
            response.raise_for_status()
            result = response.json()
        except (requests.RequestException, ValueError) as error:
            raise RuntimeError(
                f"Robometer request failed at {self.url}: {error}"
            ) from error
        predictions = self._parse_response(
            result, [len(sample.frames) for sample in samples]
        )
        for sample, prediction in zip(samples, predictions, strict=True):
            if sample.context_object_key is not None:
                expected_mode = "arm" if sample.context_object_key in {"left", "right"} else "object"
                if (result.get("outputs_context") or {}).get("context_match_mode") != expected_mode:
                    raise RuntimeError("ICON must confirm the requested context match mode")
            if sample.context_object_key is not None and (
                prediction.context_object_key != sample.context_object_key
                or prediction.context_demo_sha256 is None
            ):
                raise RuntimeError(
                    "ICON must confirm the requested matched context: "
                    f"requested {sample.context_object_key!r}, "
                    f"received {prediction.context_object_key!r}"
                )
        return predictions

    @staticmethod
    def _parse_response(
        result: Any, frame_counts: list[int]
    ) -> list[ProgressPrediction]:
        try:
            count = len(frame_counts)
            progress = result["outputs_progress"]["progress_pred"]
            success = (result.get("outputs_success") or {}).get("success_probs")
            context = result.get("outputs_context")
            selections = None
            if context is not None:
                selections = context["selections"]
                if (
                    context.get("context_match_mode") not in {"object", "arm"}
                    or len(selections) != count
                ):
                    raise ValueError("Expected one matched-context selection per sample")
            if len(progress) != count or (
                success is not None and len(success) != count
            ):
                raise ValueError(f"Expected {count} predictions, got {len(progress)}")
            predictions = []
            for index, values in enumerate(progress):
                scores = np.asarray(values, dtype=np.float32)
                if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
                    raise ValueError(
                        f"Invalid progress sequence for sample {index}: {values}"
                    )
                if len(scores) != frame_counts[index]:
                    raise ValueError(
                        f"Expected {frame_counts[index]} query-frame progress scores "
                        f"for sample {index}, got {len(scores)}; "
                        "the reward server must return query scores only"
                    )
                if (scores < 0).any() or (scores > 1).any():
                    raise ValueError(
                        f"Progress must be in [0, 1] for sample {index}, got {values}; "
                        "check the reward server's logits-to-progress conversion"
                    )
                success_scores = None
                if success is not None:
                    success_scores = np.asarray(success[index], dtype=np.float32)
                    if (
                        success_scores.ndim != 1
                        or not np.isfinite(success_scores).all()
                    ):
                        raise ValueError(f"Invalid success sequence for sample {index}")
                    if len(success_scores) != frame_counts[index]:
                        raise ValueError(
                            f"Expected {frame_counts[index]} query-frame success scores "
                            f"for sample {index}, got {len(success_scores)}; "
                            "the reward server must return query scores only"
                        )
                object_key = demo_sha = None
                if selections is not None:
                    selection = selections[index]
                    object_key = selection["context_object_key"]
                    demo_sha = selection["frames_sha256"]
                    if (
                        not isinstance(object_key, str)
                        or not object_key.strip()
                        or not isinstance(demo_sha, str)
                        or len(demo_sha) != 64
                        or any(
                            character not in "0123456789abcdef"
                            for character in demo_sha
                        )
                    ):
                        raise ValueError("Invalid object-context identity")
                    if context.get("context_match_mode") == "arm" and object_key not in {"left", "right"}:
                        raise ValueError("Arm context identity must be left or right")
                predictions.append(
                    ProgressPrediction(scores, success_scores, object_key, demo_sha)
                )
            return predictions
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise RuntimeError(f"Invalid Robometer response: {error}") from error
