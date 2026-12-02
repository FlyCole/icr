"""CPU-only bounded HTTP concurrency and transactional reward-history tests."""
from contextlib import contextmanager
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import time

import numpy as np
from omegaconf import OmegaConf
import pytest
import requests
import torch

from icl_reward import http
from icl_reward.http import ProgressPrediction, ProgressSample, RobometerClient
from icl_reward.rlinf_reward import RobometerHTTPRewardModel


def images(values):
    return np.stack([np.full((3, 4, 3), value, dtype=np.uint8) for value in values])


@contextmanager
def replica_server():
    state = {"records": [], "completed": [], "active": 0, "peak": 0,
             "fail_ids": set(), "wrong_context": False, "delay": {}, "lock": threading.Lock()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            form = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
            fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                      for part in form.iter_parts()}
            assert fields["use_frame_steps"] == b"false"
            samples = []
            for index in range(sum(key.startswith("sample_") and key.count("_") == 1 for key in fields)):
                trajectory = json.loads(fields[f"sample_{index}"])["trajectory"]
                frames = np.load(io.BytesIO(fields[trajectory["frames"]["__numpy_file__"]]), allow_pickle=False)
                assert list(frames.shape) == trajectory["frames_shape"]
                samples.append((trajectory["id"], trajectory["metadata"].get("context_object_key"), frames))
            assert len({sample[2].shape for sample in samples}) == 1
            ids = [sample[0] for sample in samples]
            with state["lock"]:
                state["records"].append({"ids": ids, "arms": [s[1] for s in samples],
                                         "shape": samples[0][2].shape})
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                failure = bool(state["fail_ids"].intersection(ids))
                delay = max((state["delay"].get(name, 0.01) for name in ids), default=0.01)
            try:
                time.sleep(delay)
                result = {"outputs_progress": {"progress_pred": [
                    [float(frame[0, 0, 0]) / 100 for frame in frames] for _, _, frames in samples]},
                    "outputs_context": {"context_match_mode": "arm", "selections": [
                        {"context_object_key": ("right" if arm == "left" else "left") if state["wrong_context"] else arm,
                         "frames_sha256": ("a" if arm == "left" else "b") * 64}
                        for _, arm, _ in samples]}}
                data = json.dumps({"error": "intentional"} if failure else result).encode()
            finally:
                with state["lock"]:
                    state["active"] -= 1
                    state["completed"].append(ids)
            # Like the real server, mark model processing complete before the
            # HTTP response is emitted; client receipt can otherwise race the
            # handler's Python bookkeeping after a fully delivered response.
            self.send_response(503 if failure else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_parallel_batches_preserve_order_shape_and_selected_context():
    with replica_server() as (url, state), RobometerClient(
            url, max_request_batch_size=2, max_concurrent_requests=2) as client:
        state["delay"]["slow0"] = .15
        samples = [ProgressSample(images([10] * 8), "task", "slow0", "left"),
                   ProgressSample(images([20]), "different task", "fast1", "right"),
                   ProgressSample(images([30] * 8), "task", "slow2", "right"),
                   ProgressSample(images([40]), "task", "fast3", "left"),
                   ProgressSample(images([50] * 2), "task", "next4", "left")]
        results = client.predict(samples)
        assert [p.endpoint for p in results] == pytest.approx([.1, .2, .3, .4, .5])
        assert [p.context_object_key for p in results] == [s.context_object_key for s in samples]
        assert [p.context_demo_sha256 for p in results] == ["a" * 64, "b" * 64, "b" * 64, "a" * 64, "a" * 64]
        assert state["completed"][0] == ["fast1", "fast3"]
        assert state["peak"] == 2
        assert all(len(record["ids"]) <= 2 for record in state["records"])
        assert {record["shape"][0] for record in state["records"]} == {1, 2, 8}


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "2", None])
def test_concurrency_option_requires_positive_integer(bad):
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        RobometerClient("http://127.0.0.1:1", max_concurrent_requests=bad)


@pytest.mark.parametrize("bad", ["frames", "task", "id", "context"])
def test_entire_input_is_validated_before_any_http_request(bad):
    with replica_server() as (url, state), RobometerClient(
            url, max_request_batch_size=1, max_concurrent_requests=2) as client:
        last = ProgressSample(images([30]), "task", "bad", "left")
        if bad == "frames":
            last = ProgressSample(images([30]).astype(np.float32), "task", "bad", "left")
        elif bad == "task":
            last = ProgressSample(images([30]), " ", "bad", "left")
        elif bad == "id":
            last = ProgressSample(images([30]), "task", object(), "left")
        else:
            last = ProgressSample(images([30]), "task", "bad", 3)
        with pytest.raises(ValueError):
            client.predict([ProgressSample(images([10]), "task", "good", "left"), last])
        assert state["records"] == []
        assert client._executor is None


def test_default_keeps_direct_predict_batch_monkeypatch_compatibility(monkeypatch):
    with RobometerClient("http://unused.invalid", max_request_batch_size=1) as client:
        calls = []
        def predict_batch(samples):
            calls.append((threading.get_ident(), [s.sample_id for s in samples]))
            return [ProgressPrediction(np.array([.5], dtype=np.float32)) for _ in samples]
        monkeypatch.setattr(client, "_predict_batch", predict_batch)
        client.predict([ProgressSample(images([10]), "task", "a"), ProgressSample(images([20]), "task", "b")])
        assert calls == [(threading.get_ident(), ["a"]), (threading.get_ident(), ["b"])]
        assert client._executor is None


def test_failure_drains_running_work_and_submits_no_unbounded_queue(monkeypatch):
    with RobometerClient("http://unused.invalid", max_request_batch_size=1,
                         max_concurrent_requests=2) as client:
        both_started = threading.Barrier(2)
        calls, finished = [], []
        def predict_batch(samples):
            name = samples[0].sample_id
            calls.append(name)
            both_started.wait(timeout=2)
            if name == "0":
                raise RuntimeError("failed first worker")
            time.sleep(.12)
            finished.append(name)
            return [ProgressPrediction(np.array([.5], dtype=np.float32))]
        monkeypatch.setattr(client, "_predict_batch", predict_batch)
        samples = [ProgressSample(images([10]), "task", str(index)) for index in range(100)]
        with pytest.raises(RuntimeError, match="failed first worker"):
            client.predict(samples)
        assert set(calls) == {"0", "1"}
        assert finished == ["1"]
        assert client._executor._work_queue.qsize() == 0


def test_sessions_are_independent_reused_and_closed_once(monkeypatch):
    original = requests.Session
    sessions = []
    class TrackingSession(original):
        def __init__(self):
            super().__init__()
            self.closes, self.posts = 0, []
            sessions.append(self)
        def close(self):
            self.closes += 1
            super().close()
        def post(self, *args, **kwargs):
            self.posts.append(threading.get_ident())
            return super().post(*args, **kwargs)
    monkeypatch.setattr(http.requests, "Session", TrackingSession)
    with replica_server() as (url, state):
        client = RobometerClient(url, max_request_batch_size=1, max_concurrent_requests=2)
        samples = [ProgressSample(images([10]), "task", str(i), "left") for i in range(4)]
        client.predict(samples)
        client.predict(samples)
        workers = list(client._executor._threads)
        assert len(sessions) == 3  # Legacy main Session + two worker-local Sessions.
        used = [s for s in sessions if s.posts]
        assert len(used) == 2
        assert all(len(set(s.posts)) == 1 for s in used)
        assert used[0].posts[0] != used[1].posts[0]
        client.close()
        client.close()
        assert all(s.closes == 1 for s in sessions)
        assert all(not worker.is_alive() for worker in workers)
        with pytest.raises(RuntimeError, match="closed"):
            client.predict(samples)


def test_close_waits_for_active_predict_before_closing_worker_sessions():
    from concurrent.futures import ThreadPoolExecutor
    with replica_server() as (url, state):
        client = RobometerClient(url, max_request_batch_size=1, max_concurrent_requests=2)
        state["delay"].update({"0": .15, "1": .15})
        samples = [ProgressSample(images([10]), "task", str(i), "left") for i in range(2)]
        try:
            with ThreadPoolExecutor(max_workers=2) as caller:
                prediction = caller.submit(client.predict, samples)
                deadline = time.monotonic() + 2
                while state["active"] != 2 and time.monotonic() < deadline:
                    time.sleep(.001)
                assert state["active"] == 2
                closing = caller.submit(client.close)
                time.sleep(.01)
                assert not closing.done()
                assert [p.endpoint for p in prediction.result(timeout=2)] == pytest.approx([.1, .1])
                closing.result(timeout=2)
            assert client._closed and client._executor is None
            assert client._worker_sessions == []
        finally:
            client.close()


def pbrs_payload(current, initial, *, starts):
    count, arms = len(current), ["left", "right"] * (len(current) // 2)
    return {"main_images": torch.from_numpy(images(current)),
        "task_descriptions": [f"task-{i}" for i in range(count)],
        "context_object_key": arms,
        "reward_initial_observation": {"main_images": torch.from_numpy(images(initial)), "context_object_key": arms},
        "reward_env_id": torch.arange(count), "reward_episode_start": torch.tensor([starts] * count),
        "reward_valid": torch.ones(count, dtype=torch.bool), "dones": torch.zeros(count, dtype=torch.bool),
        "reward_observation_frames": torch.from_numpy(images(current)[:, None]),
        "reward_frame_mask": torch.ones(count, 1, dtype=torch.bool),
        "reward_native_reward": torch.zeros(count), "reward_discount": torch.full((count,), .999**20),
        "reward_bootstrap_mask": torch.ones(count, dtype=torch.bool)}


def test_failed_parallel_reward_preserves_all_episodes_and_next_call_succeeds():
    with replica_server() as (url, state):
        model = RobometerHTTPRewardModel(OmegaConf.create({"server_url": url, "num_action_chunks": 20,
            "max_request_batch_size": 2, "max_concurrent_requests": 2,
            "context_match_mode": "arm", "reward_mode": "progress_pbrs", "pbrs_beta": .3}))
        try:
            assert model.client.max_concurrent_requests == 2
            model.compute_reward(pbrs_payload([10, 20, 30, 40], [0, 5, 10, 15], starts=True))
            def histories():
                return {key: (e.progress, e.chunk_index, e.context_demo_sha256,
                               tuple(frame.tobytes() for frame in e.frames)) for key, e in model._episodes.items()}
            before = histories()
            state["fail_ids"].add("0:chunk:2")
            state["delay"].update({"0:chunk:2": .01, "2:chunk:2": .12})
            update = pbrs_payload([30, 40, 50, 60], [10, 20, 30, 40], starts=False)
            with pytest.raises(RuntimeError, match="Robometer request failed"):
                model.compute_reward(update)
            assert state["active"] == 0
            assert histories() == before
            assert model.get_video_info() == {}
            state["fail_ids"].clear()
            result = model.compute_reward(update)
            expected = .3 * (.999**20 * torch.tensor([.3, .4, .5, .6]) - torch.tensor([.1, .2, .3, .4]))
            torch.testing.assert_close(result.sum(1), expected)
            assert all(episode.chunk_index == 2 for episode in model._episodes.values())
            assert model.get_video_info()["context_object_key"] == ["left", "right", "left", "right"]
        finally:
            model.close()


def test_parallel_context_mismatch_is_rejected_and_drained():
    with replica_server() as (url, state), RobometerClient(
            url, max_request_batch_size=1, max_concurrent_requests=2) as client:
        state["wrong_context"] = True
        samples = [ProgressSample(images([10]), "task", str(i), arm) for i, arm in enumerate(["left", "right"])]
        with pytest.raises(RuntimeError, match="confirm the requested"):
            client.predict(samples)
        assert state["active"] == 0
