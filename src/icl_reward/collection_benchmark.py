"""Opt-in collection timing/scene receipts; never installed by production queues."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import time

_INSTALLED = False


def install_receipts(env_class, directory, rollout_rounds):
    """Patch the native env, which is imported normally inside every Ray actor.

    Ray may serialize EnvWorker's class before extension registration, so
    patching EnvWorker methods does not reliably affect its remote instance.
    RoboTwinEnv is constructed after registration and retains these hooks.
    """
    if type(rollout_rounds) is not int or rollout_rounds < 1:
        raise ValueError("Benchmark rollout_rounds must be a positive integer")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original_reset = env_class.reset
    original_step = env_class.chunk_step

    @functools.wraps(original_reset)
    def reset(self, env_idx=None, env_seeds=None):
        seeds = self.reset_state_ids.tolist() if env_seeds is None else list(env_seeds)
        indices = list(range(self.num_envs)) if env_idx is None else (
            [env_idx] if isinstance(env_idx, int) else list(env_idx)
        )
        result = original_reset(self, env_idx=env_idx, env_seeds=env_seeds)
        rank = int(getattr(self.worker_info, "rank", -1))
        obs = result[0]
        tasks = obs.get("task_descriptions", [])
        record = {"kind": "reset", "rank": rank, "reset_index": self._reset_count,
                  "requested_seeds": [int(seeds[i]) for i in indices],
                  "actual_seeds": [int(self.venv.envs[i].task.ep_num) for i in indices],
                  "instructions": list(tasks), "time": time.time()}
        with (directory / f"scenes_rank_{rank}.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        return result

    @functools.wraps(original_step)
    def step(self, actions):
        result = original_step(self, actions)
        infos = result[4]
        infos = infos[-1] if isinstance(infos, (list, tuple)) else infos
        mask = infos.get("valid_action_mask") if isinstance(infos, dict) else None
        if mask is None:
            raise RuntimeError("Collection benchmark requires real-action validity masks")
        counts = mask.detach().cpu().long().sum(dim=-1).tolist()
        rank = int(getattr(self.worker_info, "rank", -1))
        if self._reset_count < 1:
            raise RuntimeError("Collection benchmark chunk executed before its first reset")
        collection = (self._reset_count - 1) // rollout_rounds
        record = {"kind": "chunk", "rank": rank,
                  "collection": collection, "reset_index": self._reset_count, "stage_id": 0,
                  "valid_actions": counts, "valid_chunks": sum(c > 0 for c in counts),
                  "native_rewards": result[1].detach().cpu().sum(dim=-1).tolist()}
        path = directory / f"chunks_rank_{rank}.jsonl"
        first = not path.exists()
        with path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if first:
            print(f"COLLECTION_BENCHMARK_CHUNK_HOOK rank={rank} collection={collection} "
                  f"reset_index={self._reset_count} valid_actions={counts}", flush=True)
        return result

    env_class.reset = reset
    env_class.chunk_step = step


def register():
    global _INSTALLED
    from . import robotwin_upstream_probe

    robotwin_upstream_probe.register()
    if _INSTALLED:
        return
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    install_receipts(RoboTwinEnv, os.environ["ICR_COLLECTION_BENCHMARK_RECEIPTS"],
                     int(os.environ["ICR_COLLECTION_BENCHMARK_ROUNDS"]))
    _INSTALLED = True
