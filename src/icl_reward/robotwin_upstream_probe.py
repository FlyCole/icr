"""Opt-in, process-local upstream VectorEnv hook for bounded integration tests.

Historical launchers use ``icl_reward`` and never install this diagnostic hook.
No simulator or installed-package file is modified. Renderer initialization is
deferred until an environment worker actually constructs its RoboTwin env.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_INSTALLED = False


def _uuid_key(value):
    return str(value).lower().removeprefix("gpu-")


def _physical_device(torch):
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    cuda_uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    matches = []
    for row in rows:
        uuid, raw_pci = [part.strip() for part in row.split(",")]
        if _uuid_key(uuid) == _uuid_key(cuda_uuid):
            domain, bus, device = raw_pci.lower().split(":")
            matches.append(f"{int(domain, 16):04x}:{bus}:{device}")
    if len(matches) != 1:
        raise RuntimeError(f"Cannot map visible CUDA UUID {cuda_uuid} to physical PCI")
    return cuda_uuid, matches[0]


def register():
    global _INSTALLED
    import icl_reward

    icl_reward.register()
    if os.environ.get("ICR_REPLAY_MMAP_DIR"):
        from .replay_mmap import install_cache_allocator

        install_cache_allocator(os.environ["ICR_REPLAY_MMAP_DIR"])
    if _INSTALLED:
        return
    # These required inputs make accidental use outside a diagnostic fail.
    source = Path(os.environ["ICR_ROBOTWIN_UPSTREAM_VECTOR"]).resolve(strict=True)
    receipts = Path(os.environ["ICR_ROBOTWIN_RENDER_RECEIPTS"]).resolve()
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = os.environ.get("ICR_ROBOTWIN_UPSTREAM_SHA256", digest)
    if digest != expected:
        raise RuntimeError("Upstream VectorEnv snapshot hash differs from launch proof")

    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    original_init = RoboTwinEnv._init_env

    @functools.wraps(original_init)
    def init_upstream(self):
        if self.cfg.task_config.get("single_thread_render", False):
            raise RuntimeError("Upstream diagnostic requires single_thread_render=false")
        os.environ["SAPIEN_DISABLE_RAY_TRACING"] = "1"
        os.environ["ASSETS_PATH"] = self.cfg.assets_path
        import torch
        import sapien
        from sapien.pysapien.render import SapienRenderer as NativeRenderer

        cuda_uuid, pci = _physical_device(torch)
        sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
        self._upstream_renderer_keeper = NativeRenderer(sapien.Device("pci:" + pci))
        # Load the exact pinned source under the module name used by RLInf.
        if source.read_bytes() != raw:
            raise RuntimeError("Pinned upstream vector source changed during the test")
        module_name = "robotwin.envs.vector_env"
        spec = importlib.util.spec_from_file_location(module_name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        original_init(self)

        reset = self.venv.reset
        reset_count = 0
        worker_rank = int(getattr(self.worker_info, "rank", os.environ.get("RANK", -1)))
        receipts.mkdir(parents=True, exist_ok=True)
        receipt_path = receipts / f"env_rank_{worker_rank}_pid_{os.getpid()}.json"

        @functools.wraps(reset)
        def reset_and_verify(*args, **kwargs):
            nonlocal reset_count
            result = reset(*args, **kwargs)
            actual = [env.task.scene.render_system.device.pci_string.lower()
                      for env in self.venv.envs]
            if len(actual) != self.num_envs or any(value != pci for value in actual):
                raise RuntimeError(f"Renderer placement mismatch: expected {pci}, got {actual}")
            reset_count += 1
            report = {
                "status": "passed", "time": time.time(), "pid": os.getpid(),
                "worker_rank": worker_rank, "num_envs": self.num_envs,
                "cuda_uuid": cuda_uuid, "render_pci_expected": pci,
                "render_pci_actual": actual, "reset_count": reset_count,
                "upstream_vector_sha256": digest, "upstream_vector_path": str(source),
                "vector_class_module": self.venv.__class__.__module__,
                "vector_class_source": str(source),
                "single_thread_render": False,
            }
            temporary = receipt_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(receipt_path)
            print("UPSTREAM_RENDER_PROOF " + json.dumps(report), flush=True)
            return result

        self.venv.reset = reset_and_verify

    RoboTwinEnv._init_env = init_upstream
    _INSTALLED = True
