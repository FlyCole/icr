"""Run native experts in isolated processes, returning proofs in candidate order."""

from contextlib import suppress
import ctypes
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time


class ExpertPoolError(SystemExit):
    """Infrastructure failures must escape the validator's per-candidate exception handler."""


def serve_expert_pipe(factory):
    """Run in each child. Native stdout/stderr still go to the ordinary validation log."""
    parent = int(os.environ["ICR_EXPERT_PARENT_PID"])
    if os.getppid() != parent:
        raise SystemExit("Native expert coordinator exited before startup")
    # Linux PR_SET_PDEATHSIG. SIGKILL also interrupts a worker stuck inside a native planner.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not bind the native expert to its coordinator")
    if os.getppid() != parent:
        raise SystemExit("Native expert coordinator exited during startup")
    fd = int(os.environ["ICR_EXPERT_RESULT_FD"])
    os.set_inheritable(fd, False)
    with os.fdopen(fd, "w", buffering=1) as results, factory() as checker:
        print('{"ready":true}', file=results, flush=True)
        for line in sys.stdin:
            seed = int(line)
            proof = checker(seed)
            print(json.dumps({"seed": seed, "proof": proof}, allow_nan=False), file=results, flush=True)


def _worker_command(settings):
    command = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_motus_repeats.py")), "--expert-pipe"]
    for key in ("task", "train_seeds", "candidate_eval", "output", "state_dir", "max_actions", "max_attempts",
                "max_seconds", "attempt_timeout", "max_worker_restarts"):
        command.extend(["--" + key.replace("_", "-"), str(getattr(settings, key))])
    return command


class _Worker:
    def __init__(self, command):
        self.fd, write_fd = os.pipe()
        self.buffer = bytearray()
        self.index = None
        self.ready = False
        env = dict(os.environ, ICR_EXPERT_RESULT_FD=str(write_fd), ICR_EXPERT_PARENT_PID=str(os.getpid()))
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, pass_fds=(write_fd,), env=env)
        except BaseException:
            os.close(self.fd)
            raise
        finally:
            os.close(write_fd)

    def submit(self, index, seed):
        try:
            self.process.stdin.write(f"{seed}\n".encode())
            self.process.stdin.flush()
        except OSError as error:
            raise ExpertPoolError(f"Native expert {self.process.pid} stopped accepting candidates: {error}") from error
        self.index = index

    def read(self):
        try:
            chunk = os.read(self.fd, 65536)
        except OSError as error:
            raise ExpertPoolError(f"Could not read the proof channel for native expert {self.process.pid}: {error}") from error
        if not chunk:
            raise ExpertPoolError(f"Native expert {self.process.pid} closed its proof channel (exit {self.process.poll()})")
        self.buffer.extend(chunk)
        # At most one candidate may be outstanding per expert, so it can emit one line.
        if not self.buffer.endswith(b"\n"):
            return None
        try:
            message = json.loads(self.buffer)
        except (UnicodeDecodeError, ValueError) as error:
            raise ExpertPoolError(f"Invalid proof from native expert {self.process.pid}: {error}") from error
        self.buffer.clear()
        if not isinstance(message, dict):
            raise ExpertPoolError("Native expert returned an invalid message")
        return message


class OrderedExpertPool:
    def __init__(self, settings, candidates, next_index, width):
        if width < 1 or not 0 <= next_index <= len(candidates):
            raise ValueError("Invalid prefetch width or candidate cursor")
        self.settings = settings
        self.candidates = candidates
        self.width = min(width, len(candidates) - next_index)
        self.next_result = next_index
        self.next_submit = next_index
        self.workers = []
        self.finished = {}
        self.selector = None

    def __enter__(self):
        if self.selector is not None or self.workers:
            raise RuntimeError("An expert pool can be entered once")
        self.selector = selectors.DefaultSelector()
        try:
            for _ in range(self.width):
                worker = _Worker(_worker_command(self.settings))
                self.workers.append(worker)
                self.selector.register(worker.fd, selectors.EVENT_READ, worker)
            deadline = time.monotonic() + max(300, self.settings.attempt_timeout)
            while any(not worker.ready for worker in self.workers):
                self._receive(deadline)
        except BaseException:
            self.close()
            raise
        return self

    def _receive(self, deadline):
        events = self.selector.select(max(0, deadline - time.monotonic()))
        if not events:
            raise ExpertPoolError("Timed out waiting for a native scene expert; the validation checkpoint is preserved")
        for key, _ in events:
            worker = key.data
            message = worker.read()
            if message is None:
                continue
            if not worker.ready and message == {"ready": True}:
                worker.ready = True
                continue
            index = worker.index
            if (index is None or message.get("seed") != self.candidates[index]
                    or type(message.get("seed")) is not int or not isinstance(message.get("proof"), dict)):
                raise ExpertPoolError(f"Unexpected candidate proof from native expert {worker.process.pid}: {message!r}")
            proof = message["proof"]
            if (type(proof.get("setup_demo_success")) is not bool or type(proof.get("play_once_success")) is not bool
                    or type(proof.get("actual_seed")) is not int):
                raise ExpertPoolError(f"Missing native proof fields for candidate {self.candidates[index]}")
            self.finished[index] = proof
            worker.index = None

    def _dispatch(self):
        # A slow early candidate cannot allow faster siblings to scan the whole set ahead.
        limit = min(len(self.candidates), self.next_result + 2 * self.width)
        for worker in self.workers:
            if self.next_submit >= limit:
                break
            if worker.index is None:
                worker.submit(self.next_submit, self.candidates[self.next_submit])
                self.next_submit += 1

    def __call__(self, seed):
        index = self.next_result
        if index >= len(self.candidates) or self.candidates[index] != seed:
            raise ExpertPoolError(f"Validator and expert pool disagree at candidate index {index}, received {seed}")
        # Leave ordinary hung checks to the existing outer watchdog, which can restart
        # the coordinator and skip the interrupted candidate using its persisted cursor.
        deadline = time.monotonic() + self.settings.attempt_timeout + 30
        self._dispatch()
        while index not in self.finished:
            self._receive(deadline)
            self._dispatch()
        self.next_result += 1
        return self.finished.pop(index)

    def close(self):
        if self.selector is None:
            return
        # Tell all children to wind down before waiting on any one of them.
        for worker in self.workers:
            with suppress(OSError):
                worker.process.stdin.close()
        for grace in (1, 2):
            deadline = time.monotonic() + grace
            for worker in self.workers:
                try:
                    worker.process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        if grace == 1:
                            worker.process.terminate()
                        else:
                            worker.process.kill()
        for worker in self.workers:
            worker.process.wait()
            os.close(worker.fd)
        self.selector.close()
        self.selector = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
