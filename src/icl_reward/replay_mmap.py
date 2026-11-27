"""Opt-in file-backed CPU replay cache, with unchanged tensors and sampling.

The stage supervisor supplies a fresh owned directory and removes its files
only after the worker processes have exited. Linux can reclaim mapped cache
pages through the NVMe backing files instead of anonymous-memory swap.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import tempfile


_DIRECTORY: Path | None = None


def install_cache_allocator(directory: str | Path) -> None:
    """Replace only CPU storage allocation; replay indexing stays upstream."""
    import torch
    from rlinf.data.storage.replay.buffer import TrajectoryCache

    global _DIRECTORY
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Replay mmap directory must already exist")
    if _DIRECTORY is not None:
        if _DIRECTORY != root:
            raise RuntimeError("Replay mmap allocator already uses a different directory")
        return
    original = TrajectoryCache._alloc_buffer_like

    @functools.wraps(original)
    def allocate(self, trajectory: dict, total_samples: int) -> dict:
        result = {}
        for key, value in trajectory.items():
            if isinstance(value, torch.Tensor):
                shape = (total_samples, *value.shape[1:])
                count = math.prod(shape)
                if value.device.type == "cpu" and count:
                    fd, filename = tempfile.mkstemp(
                        prefix=f"cache-{os.getpid()}-", suffix=".bin", dir=root,
                    )
                    os.close(fd)
                    try:
                        result[key] = torch.from_file(
                            filename, shared=True, size=count, dtype=value.dtype, device="cpu",
                        ).reshape(shape)
                    except BaseException:
                        Path(filename).unlink(missing_ok=True)
                        raise
                else:
                    result[key] = torch.empty(shape, dtype=value.dtype, device=value.device)
            elif isinstance(value, dict):
                result[key] = allocate(self, value, total_samples)
            else:
                result[key] = value
        return result

    TrajectoryCache._alloc_buffer_like = allocate
    _DIRECTORY = root
    print(f"REPLAY_MMAP_CACHE directory={root} pid={os.getpid()}", flush=True)
