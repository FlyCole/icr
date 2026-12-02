"""Evaluate the official 150 Motus scenes using equally sized simulator waves on two GPUs."""

import functools
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from rlinf.envs.sim.robotwin.seed_utils import partition_success_seeds

RANK_EPISODES = 75


def _schedule(seeds, seed, rank, lanes):
    if lanes not in (1, 2, 3, 4) or rank not in (0, 1):
        raise ValueError("Final evaluation requires two ranks with one to four lanes each")
    seeds = [int(value) for value in seeds]
    if len(seeds) != 2 * RANK_EPISODES or len(set(seeds)) != len(seeds):
        raise ValueError("Final evaluation requires the original 150 distinct requested seeds")
    real = partition_success_seeds(torch.tensor(seeds, dtype=torch.long), base_seed=seed,
                                   seed_offset=rank, total_num_processes=2, num_group=1).tolist()
    # Repeat each rank's first scene in its last wave's spare lane, outside the 75 scored slots.
    return real, real + real[: -len(real) % lanes]


def install_final_layout(env_class, lanes):
    original_init = env_class._init_reset_state_ids
    original_step = env_class.chunk_step
    installed = getattr(original_init, "_icr_final_lanes", None)
    if installed is not None:
        if installed != lanes:
            raise ValueError("Cannot change lanes on an initialized evaluator")
        return

    @functools.wraps(original_init)
    def init(self):
        original_init(self)
        if not self.cfg.is_eval:
            return
        if (self.num_envs != lanes or self.num_group != lanes or self.total_num_processes != 2
                or self.use_fixed_reset_state_ids or self.cfg.rollout_epoch != math.ceil(RANK_EPISODES / lanes)
                or not self.auto_reset or not self.ignore_terminations):
            raise ValueError("Unexpected rank, lane, reset or wave configuration for the final evaluation")
        seeds = json.loads(Path(self.cfg.seeds_path).read_text())[self.task_name]["success_seeds"]
        real, scheduled = _schedule(seeds, self.base_seed, self.seed_offset, lanes)
        if self.success_seeds is None or self.success_seeds.tolist() != real[:len(real) // lanes * lanes]:
            raise ValueError("Production seed partition differs from the frozen two-rank evaluation schedule")
        self.success_seeds = self.success_seeds.new_tensor(scheduled)
        self._current_seed_index = 0
        self.update_reset_state_ids()

    @functools.wraps(original_step)
    def chunk_step(self, actions):
        if not self.cfg.is_eval:
            return original_step(self, actions)
        wave = self._icr_eval_wave
        result = original_step(self, actions)
        if self._icr_eval_wave == wave:
            return result
        real_lanes = min(lanes, RANK_EPISODES - wave * lanes)
        if self._icr_eval_wave != wave + 1 or real_lanes <= 0:
            raise ValueError("Unexpected extra episode boundary in final evaluation")
        if real_lanes == lanes:
            return result
        obs, rewards, terminated, truncated, infos = result
        if not torch.logical_or(terminated, truncated).any(dim=1).all().item():
            raise ValueError("Expected all lanes to reach the final boundary together")
        # Native auto-reset, scene recording, and observations already include every lane.
        # EnvWorker selects *all* reported episode metrics using these two returned masks.
        terminated = terminated.clone()
        truncated = truncated.clone()
        terminated[real_lanes:] = False
        truncated[real_lanes:] = False
        return obs, rewards, terminated, truncated, infos

    init._icr_final_lanes = lanes
    env_class._init_reset_state_ids = init
    env_class.chunk_step = chunk_step


def register():
    from . import eval_layout_probe
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    if os.environ.get("RLINF_EXT_MODULE") == "evaluate_motus_repeats":
        from evaluate_motus_repeats import read_scene_set
        from . import validated_scene_reset

        # The upstream renderer hook loads a pinned VectorEnv module immediately
        # before calling this inner initializer. Other evaluation suites use
        # their original reset protocol.
        validated_scene_reset.install(RoboTwinEnv, read_scene_set)
    eval_layout_probe.register()
    install_final_layout(RoboTwinEnv, int(os.environ["ICR_FINAL_EVAL_LANES"]))


def production_evidence(directory, *, seeds, seed, lanes, task):
    """Check every scheduled scene and count official-slot successes even when native retries coincide."""
    directory = Path(directory)
    if {p.name for p in directory.glob("rank_*.jsonl")} != {"rank_0.jsonl", "rank_1.jsonl"}:
        raise ValueError("Final evaluation is missing a rank or has extraneous evidence")
    expected_by_rank = {}
    real_rows, padding = [], []
    digests = []
    for rank in (0, 1):
        real, scheduled = _schedule(seeds, seed, rank, lanes)
        expected_by_rank[rank] = real
        raw = (directory / f"rank_{rank}.jsonl").read_bytes()
        digests.append(hashlib.sha256(raw).digest())
        records = [json.loads(line) for line in raw.splitlines()]
        if len(records) * lanes != len(scheduled):
            raise ValueError(f"Wrong number of waves for final evaluation rank {rank}")
        for wave, row in enumerate(records):
            if ((row["task"], row["rank"], row["wave"]) != (task, rank, wave)
                    or [s["lane"] for s in row["scenes"]] != list(range(lanes))):
                raise ValueError(f"Wrong scene order for final evaluation rank {rank}")
            for lane, scene in enumerate(row["scenes"]):
                slot = wave * lanes + lane
                if (scene["requested_seed"] != scheduled[slot] or type(scene["actual_seed"]) is not int
                        or type(scene["success"]) is not bool or not scene["instruction"]
                        or not isinstance(scene["scene"], dict)):
                    raise ValueError(f"Invalid final scene receipt for rank {rank} slot {slot}")
                target = real_rows if slot < RANK_EPISODES else padding
                target.append(dict(scene, rank=rank, wave=wave))
    return dict(episodes=len(real_rows), successes=sum(r["success"] for r in real_rows),
                padded_slots=len(padding), expected_by_rank=expected_by_rank,
                scene_evidence=real_rows, padding_evidence=padding,
                evidence_sha256=hashlib.sha256(b"".join(digests)).hexdigest())
