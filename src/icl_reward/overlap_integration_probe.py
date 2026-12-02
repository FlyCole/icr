"""Opt-in receipts for the native reset/reward-replica integration diagnostic.

This records host intervals and hashes without synchronizing CUDA, changing RNG,
replacing simulator observations, or changing the learning schedule. Host RPC or
optimizer intervals are never presented as proof of CUDA kernel overlap.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

_LOCK = threading.RLock()
_INSTALLED = False
_DRIVER_INSTALLED = False
_HANDLES = []
_PENDING = {}
_PHASE = 0


def _write(directory, kind, **details):
    record = {"kind": kind, "pid": os.getpid(), "time": time.time(), **details}
    with _LOCK:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"events_pid_{os.getpid()}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def _array_hash(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    import numpy as np
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _observation_hashes(obs):
    return {key: _array_hash(obs[key]) for key in ("main_images", "wrist_images", "states")
            if obs.get(key) is not None}


def _callers():
    frame = sys._getframe(1)
    try:
        while frame is not None:
            yield frame
            frame = frame.f_back
    finally:
        del frame


def install_native(env_class, directory):
    """Wrap the late-imported native class, which survives Ray serialization."""
    original_reset, original_step = env_class.reset, env_class.chunk_step

    @functools.wraps(original_reset)
    def reset(self, *args, **kwargs):
        prefetched = any(frame.f_code.co_name == "prefetch_train_bootstrap" for frame in _callers())
        started = time.time()
        result = original_reset(self, *args, **kwargs)
        finished = time.time()
        obs = result[0]
        rank = int(getattr(self.worker_info, "rank", -1))
        reset_index = int(self._reset_count)
        self._icr_integration_pending_first_chunk = reset_index
        _write(directory, "reset", rank=rank, reset_index=reset_index,
               started=started, finished=finished, prefetched=prefetched,
               actual_seeds=[int(sub.task.ep_num) for sub in self.venv.envs],
               instructions=list(obs.get("task_descriptions", [])),
               context_keys=list(obs.get("context_object_key", [])),
               observation_hashes=_observation_hashes(obs))
        return result

    @functools.wraps(original_step)
    def step(self, actions):
        reset_index = getattr(self, "_icr_integration_pending_first_chunk", None)
        if reset_index is not None:
            action_hash = _array_hash(actions)
        result = original_step(self, actions)
        if reset_index is not None:
            self._icr_integration_pending_first_chunk = None
            obs = result[0]
            if isinstance(obs, (tuple, list)):
                obs = obs[-1]
            _write(directory, "first_chunk", rank=int(getattr(self.worker_info, "rank", -1)),
                   reset_index=reset_index, action_sha256=action_hash,
                   observation_hashes=_observation_hashes(obs))
        return result

    env_class.reset, env_class.chunk_step = reset, step


def install_optimizer_hooks(directory):
    """Record only actual SAC actor/critic optimizer steps via global hooks."""
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    def before(optimizer, args, kwargs):
        for frame in _callers():
            worker = frame.f_locals.get("self")
            if worker is None or not hasattr(worker, "qf_optimizer"):
                continue
            kind = ("critic" if optimizer is worker.qf_optimizer else
                    "actor" if optimizer is getattr(worker, "optimizer", None) else None)
            if kind is None:
                continue
            _PENDING[id(optimizer)] = {
                "rank": int(worker._rank), "optimizer": kind,
                "global_step": int(getattr(worker, "version", -1)),
                "update_step": int(worker.update_step), "started": time.time(),
            }
            break

    def after(optimizer, args, kwargs):
        details = _PENDING.pop(id(optimizer), None)
        if details is not None:
            _write(directory, "optimizer_step", **details, finished=time.time())

    _HANDLES.extend((register_optimizer_step_pre_hook(before), register_optimizer_step_post_hook(after)))


def install_driver(directory):
    """Timestamp actual distributed actor-training result-completion intervals.

    Call before running the official training entrypoint. The original result
    object and wait implementation are preserved, including exception handling.
    """
    global _DRIVER_INSTALLED
    if _DRIVER_INSTALLED:
        return
    from rlinf.scheduler.worker.worker_group import WorkerGroupFuncResult
    original = WorkerGroupFuncResult._wait_for_results

    @functools.wraps(original)
    def wait_for_results(self):
        global _PHASE
        tracked = self._func_name == "run_training" and "SAC" in self._cls_name
        if not tracked:
            return original(self)
        with _LOCK:
            phase = _PHASE
            _PHASE += 1
        started = time.time()
        _write(directory, "actor_phase_started", phase=phase, started=started)
        try:
            return original(self)
        finally:
            _write(directory, "actor_phase", phase=phase, started=started,
                   finished=time.time(), failed=getattr(self, "_wait_error", None) is not None)

    WorkerGroupFuncResult._wait_for_results = wait_for_results
    _DRIVER_INSTALLED = True


def register():
    """Chain the exact suite registration, then opt into receipt-only hooks."""
    global _INSTALLED
    from . import robotwin_suite_context
    robotwin_suite_context.register()
    if _INSTALLED:
        return
    directory = Path(os.environ["ICR_OVERLAP_INTEGRATION_RECEIPTS"])
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv
    install_native(RoboTwinEnv, directory)
    install_optimizer_hooks(directory)
    _write(directory, "hooks_installed", worker_name=os.environ.get("WORKER_NAME"))
    _INSTALLED = True


def validate_receipts(directory, expected_overlap):
    """Fail closed if hooks were absent or the full 8-env/20:10 smoke was missed."""
    rows = [json.loads(line) for path in Path(directory).glob("events_pid_*.jsonl")
            for line in path.read_text().splitlines()]
    resets = [row for row in rows if row["kind"] == "reset"]
    chunks = [row for row in rows if row["kind"] == "first_chunk"]
    optimizers = [row for row in rows if row["kind"] == "optimizer_step"]
    phases = sorted((row for row in rows if row["kind"] == "actor_phase"), key=lambda row: row["phase"])
    if len(phases) != 2 or any(row["failed"] for row in phases):
        raise RuntimeError("Missing two completed real SAC driver phases")
    overlaps = []
    for rank in (0, 1):
        rank_resets = sorted((row for row in resets if row["rank"] == rank), key=lambda row: row["reset_index"])
        rank_chunks = sorted((row for row in chunks if row["rank"] == rank), key=lambda row: row["reset_index"])
        if len(rank_resets) != 2 or len(rank_chunks) != 2:
            raise RuntimeError("Need two native resets and first chunks per rank")
        if [row["reset_index"] for row in rank_resets] != [row["reset_index"] for row in rank_chunks]:
            raise RuntimeError("A native reset was repeated or not consumed by collection")
        if any(len(row["actual_seeds"]) != 4 for row in rank_resets):
            raise RuntimeError("Integration diagnostic requires four native environments per rank")
        if [row["prefetched"] for row in rank_resets] != [False, bool(expected_overlap)]:
            raise RuntimeError("Native reset call stack did not match requested overlap")
        for step in (0, 1):
            for kind, count in (("critic", 20), ("actor", 10)):
                selected = [row for row in optimizers if row["rank"] == rank
                            and row["global_step"] == step and row["optimizer"] == kind]
                if len(selected) != count:
                    raise RuntimeError(f"Missing actual SAC {kind} optimizer steps: rank={rank}, step={step}")
        if expected_overlap:
            reset = rank_resets[1]
            duration = max(0., min(reset["finished"], phases[0]["finished"])
                           - max(reset["started"], phases[0]["started"]))
            if duration <= 0:
                raise RuntimeError("Prefetched reset did not overlap an actual actor-training call")
            host_optimizer_overlap = sum(max(0., min(reset["finished"], row["finished"])
                - max(reset["started"], row["started"])) for row in optimizers if row["rank"] == rank)
            overlaps.append({"rank": rank, "reset_actor_phase_intersection_seconds": duration,
                             "reset_host_optimizer_intersection_seconds": host_optimizer_overlap})
    return {"passed": True, "native_resets": len(resets), "consumed_reset_batches": len(chunks),
            "actual_optimizer_steps_per_rank": {"critic": 40, "actor": 20},
            "prefetched_reset_per_rank": int(bool(expected_overlap)), "overlaps": overlaps,
            "timing_limit": "Host actor/optimizer intervals; no CUDA-kernel-overlap claim",
            "scene_inputs": [{key: row[key] for key in ("rank", "reset_index", "actual_seeds", "instructions", "context_keys", "observation_hashes")}
                             for row in sorted(resets, key=lambda row: (row["rank"], row["reset_index"]))],
            "first_action_hashes": [{key: row[key] for key in ("rank", "reset_index", "action_sha256", "observation_hashes")}
                                    for row in sorted(chunks, key=lambda row: (row["rank"], row["reset_index"]))]}
