#!/usr/bin/env python3
"""CPU PBRS fixture against an explicitly supplied private reward HTTP service.

This worker imports the actual RLInf reward adapter, never either model server.
The caller owns the service lifetime and GPU routing. Native outcomes are test
fixtures rather than claims about success of the demonstration video prefixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--context-bank", type=Path, required=True)
    parser.add_argument("--method", choices=("icon", "robometer"), required=True)
    parser.add_argument("--concurrency", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parsed = urlparse(args.url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.port is None or parsed.port in {8000, 8002}
            or parsed.username is not None or parsed.password is not None):
        parser.error("Use the caller-owned loopback service on a nonproduction ephemeral port")
    if args.output.exists() or args.output.suffix != ".pt":
        parser.error("Use a fresh .pt output file")
    return args


def load_demonstrations(context_bank):
    """Load the same digest-checked arrays/instructions as the parent benchmark."""
    import numpy as np

    bank = json.loads(context_bank.read_text())
    keys = sorted(bank["demos"])
    if not keys:
        raise ValueError("Context bank contains no demonstrations")
    demos, instructions = {}, {}
    for key in keys:
        entry = bank["demos"][key]
        demo_dir = Path(entry["demo_path"])
        if not demo_dir.is_absolute():
            demo_dir = context_bank.parent / demo_dir
        frames_path = demo_dir / "frames.npy" if demo_dir.is_dir() else demo_dir
        metadata = json.loads(frames_path.with_name("metadata.json").read_text())
        digest = hashlib.sha256(frames_path.read_bytes()).hexdigest()
        if digest != metadata["frames_sha256"] or digest != entry.get("frames_sha256", digest):
            raise RuntimeError("Query/context demonstration digest mismatch")
        frames = np.load(frames_path, mmap_mode="r", allow_pickle=False)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 61:
            raise ValueError("PBRS fixture requires at least 61 uint8 RGB demonstration frames")
        instruction = metadata["task_instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Demonstration task instruction must be nonempty text")
        demos[key] = frames
        instructions[key] = instruction
    return keys, demos, instructions


def reward_trace(concurrency, *, url, method, keys, demos, instructions):
    """The parent's three-chunk fixture, with the same actual adapter/metadata."""
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from icl_reward.rlinf_reward import RobometerHTTPRewardModel
    from rlinf.utils.env_helpers.reward_context import RewardEpisodeContext, build_reward_chunk_metadata

    context = RewardEpisodeContext(8)
    arm_keys = [keys[row % len(keys)] for row in range(8)]
    offsets = [0] * 8
    model = RobometerHTTPRewardModel(OmegaConf.create({
        "server_url": url, "reward_mode": "progress_pbrs", "pbrs_beta": 0.3,
        "context_match_mode": "arm" if method == "icon" else "fixed",
        "num_action_chunks": 20, "max_frames": 8, "max_request_batch_size": 2,
        "max_concurrent_requests": concurrency,
    }))
    rewards, infos = [], []

    def observation(indices):
        result = {"main_images": torch.from_numpy(np.stack([
            demos[key][index] for key, index in zip(arm_keys, indices, strict=True)]).copy())}
        if method == "icon":
            result["context_object_key"] = list(arm_keys)
        return result

    try:
        for step in range(3):
            counts = [20] * 8 if step == 0 else ([7, 7, 13, 13, 20, 20, 20, 20]
                      if step == 1 else [0, 0, 0, 0, 20, 20, 20, 20])
            before_obs = observation(offsets)
            endpoints = [offset + count for offset, count in zip(offsets, counts, strict=True)]
            after_obs = observation(endpoints)
            frames = [observation([offset + min(action + 1, count)
                for offset, count in zip(offsets, counts, strict=True)]) for action in range(20)]
            valid = torch.arange(20)[None, :] < torch.tensor(counts)[:, None]
            native = torch.zeros(8, 20)
            success_rows = (0, 1) if step == 1 else ((4, 5) if step == 2 else ())
            terminal = torch.zeros(8, 20, dtype=torch.bool)
            for row in success_rows:
                native[row, -1] = 1
                terminal[row, counts[row] - 1] = True
            dones = torch.tensor([step >= 1] * 4 + [step == 2] * 4)
            metadata = build_reward_chunk_metadata(
                frames, valid_action_mask=valid, final_observation=after_obs,
                dones=dones, env_infos={"success": native.sum(-1).bool()},
                native_rewards=native, terminations=terminal, gamma=0.999,
                num_action_chunks=20, bootstrap_type="standard",
            )
            payload = {**after_obs, "task_descriptions": [instructions[key] for key in arm_keys],
                       "dones": dones, **context.build(before_obs), **metadata}
            value = model.compute_reward(payload)
            if step == 2 and torch.count_nonzero(value[:4]):
                raise AssertionError("Padding received rewards")
            rewards.append(value.clone())
            infos.append(model.get_video_info())
            context.advance(dones, auto_reset=False)
            offsets = endpoints
        if model._episodes:
            raise AssertionError("Ended episode history was retained")
        return rewards, infos
    finally:
        model.close()


def assert_pbrs_semantics(rewards, infos):
    """Check termination, timeout, endpoint reuse and telescoping independently."""
    import torch

    discount, beta = 0.999**20, 0.3
    for step, (reward, info) in enumerate(zip(rewards, infos, strict=True)):
        if reward.shape != (8, 20) or torch.count_nonzero(reward[:, :-1]):
            raise AssertionError("Expected one reward at the chunk's final storage position")
        active = info["valid"]
        expected_mask = torch.ones(8, dtype=torch.bool)
        if step == 1:
            expected_mask[:2] = False
        if step == 2:
            expected_mask[4:6] = False
        torch.testing.assert_close(info["bootstrap_mask"][active], expected_mask[active])
        torch.testing.assert_close(info["discount"][active],
            torch.full_like(info["discount"][active], discount), rtol=0, atol=1e-12)
        terminal = active & ~expected_mask
        timeout = torch.zeros(8, dtype=torch.bool)
        if step == 1:
            timeout[2:4] = True
        if step == 2:
            timeout[6:8] = True
        if terminal.any():
            if torch.count_nonzero(info["next_potential"][terminal]):
                raise AssertionError("True termination retained a next potential")
            torch.testing.assert_close(info["native_reward"][terminal],
                torch.ones_like(info["native_reward"][terminal]), rtol=0, atol=0)
        if timeout.any():
            torch.testing.assert_close(info["next_potential"][timeout],
                info["progress"][timeout].double(), rtol=0, atol=1e-6)
            timeout_reward = beta * (discount * info["progress"][timeout].double()
                                     - info["previous_progress"][timeout].double())
            torch.testing.assert_close(reward[timeout, -1].double(), timeout_reward, rtol=0, atol=1e-6)
            if torch.count_nonzero(info["native_reward"][timeout]):
                raise AssertionError("Timeout unexpectedly received native success")
        expected = info["native_reward"][active] + beta * (
            discount * info["next_potential"][active] - info["previous_progress"][active].double())
        torch.testing.assert_close(reward[active, -1].double(), expected, rtol=0, atol=1e-6)
        if step:
            torch.testing.assert_close(info["previous_progress"][active],
                infos[step - 1]["progress"][active], rtol=0, atol=0)
    if infos[2]["valid"][:4].any() or torch.count_nonzero(rewards[2][:4]):
        raise AssertionError("Post-terminal padding was not skipped")
    residuals = []
    for row, chunks in ((0, 2), (1, 2), (4, 3), (5, 3)):
        shaped = sum(discount**index * float(rewards[index][row].sum()) for index in range(chunks))
        sparse = discount**(chunks - 1)
        p0 = float(infos[0]["previous_progress"][row])
        residuals.append(abs(shaped - sparse + beta * p0))
    if max(residuals) > 1e-6:
        raise AssertionError("Nonbootstrapped PBRS return failed to telescope")
    return max(residuals)


def main():
    args = arguments()
    # This client worker has no reason to access a GPU or import model servers.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/rlinf")]
    import torch

    torch.set_num_threads(1)
    keys, demos, instructions = load_demonstrations(args.context_bank)
    rewards, infos = reward_trace(args.concurrency, url=args.url, method=args.method,
                                 keys=keys, demos=demos, instructions=instructions)
    residual = assert_pbrs_semantics(rewards, infos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save({"rewards": rewards, "infos": infos}, stream)
    print(json.dumps({"passed": True, "output": str(args.output), "concurrency": args.concurrency,
                      "nonbootstrapped_return_max_residual": residual,
                      "success_timeout_masks_and_potentials_checked": True}), flush=True)


if __name__ == "__main__":
    main()
