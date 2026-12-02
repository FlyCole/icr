#!/usr/bin/env python3
"""Resume the refined queue in Motus, ICON, sparse, then Robometer order."""

from resume_motus_after_handover_skip import AfterHandoverSkip, continuation
from resume_motus_with_icon_gate import gate_decision as compare_icon
from resume_motus_with_icon_gate import main as resume


METHOD_ORDER = ("motus", "icon", "simulator", "robometer")


def gate_decision(task, results, method):
    """A base-policy loss closes both gates even when sparse was never run."""
    if method not in ("simulator", "robometer"):
        raise ValueError(f"No ICON gate for {method}")
    primary = compare_icon(task, results, baselines=("motus",))
    if method == "simulator" or primary["decision"] != "run":
        return primary
    return compare_icon(task, results)


class StagedIconGatedSuite(AfterHandoverSkip):
    def __init__(self, args, manifest):
        self._verified_task = None
        self._held_out_sha = None
        super().__init__(args, manifest)
        self.state.update(methods=list(METHOD_ORDER), icon_gate_decisions={})

        saved = self.out / "results.json"
        self._published = {}
        if saved.exists():
            inherited = {(row["task"], row["method"]) for row in self.results}
            for row in continuation.read_json(saved)["results"]:
                key = (row["task"], row["method"])
                if key in self._published:
                    raise RuntimeError(f"Duplicate published result: {key}")
                self._published[key] = row
                if key not in inherited:
                    directory = continuation.suite.task_directory(self.out, key[0], self.tasks) / key[1]
                    stages = ("eval",) if key[1] == "motus" else ("train", "eval")
                    for stage in stages:
                        if not (directory / stage / "completed.json").is_file():
                            raise RuntimeError(f"Published {key} lacks its {stage} receipt")

    def publish_results(self):
        # The base loop rebuilds results from stage evidence on every resume.
        # Keep the full published table visible until every old row is verified.
        rows = {(row["task"], row["method"]): row for row in self.results}
        for failure in self.state["failures"]:
            if any(task == failure["task"] and failure["method"] in ("all", method)
                   for task, method in self._published):
                raise RuntimeError(f"Could not verify a published result: {failure}")
        if not self._published.keys() <= rows.keys():
            return
        for key, previous in self._published.items():
            if previous != rows[key]:
                raise RuntimeError(f"Verified result differs from its published row: {key}")
        self.results[:] = [rows[key] for key in self._published] + [
            row for key, row in rows.items() if key not in self._published
        ]
        super().publish_results()

    def ensure_seeds(self, task):
        path = super().ensure_seeds(task)
        self._verified_task = task
        self._held_out_sha = continuation.sha(path)
        return path

    def execution_plan(self):
        return tuple((task, self._eligible_methods(task, methods)) for task, methods in super().execution_plan())

    def _eligible_methods(self, task, methods):
        # The launcher enumerates candidate methods for preflight. During
        # execution, each yield follows publication of the previous method.
        for method in METHOD_ORDER:
            if method not in methods:
                continue
            if (self._verified_task == task and method in ("simulator", "robometer")
                    and not self._allow_method(task, method)):
                continue
            yield method

    def _allow_method(self, task, method):
        directory = continuation.suite.task_directory(self.out, task, self.tasks)
        record = gate_decision(task, self.results, method)
        hashes = {m: continuation.sha(directory / m / "eval/completed.json") for m in record["successes"]}
        record.update(task=task, method=method, episodes=150, held_out_sha256=self._held_out_sha,
                      eval_receipt_sha256=hashes)
        keep_completed = (directory / method / "eval/completed.json").is_file()
        if keep_completed and not (directory / method / "train/completed.json").is_file():
            raise RuntimeError(f"Existing evaluation lacks its training receipt: {task}/{method}")
        if keep_completed and record["decision"] != "run":
            record["retained_existing_evaluation"] = True

        path = directory / f"icon_gate_{method}.json"
        previous = continuation.read_json(path) if path.exists() else None
        if previous != record:
            if previous is not None and (
                previous["decision"] != "incomplete"
                or previous["held_out_sha256"] != self._held_out_sha
                or any(hashes.get(m) != digest for m, digest in previous["eval_receipt_sha256"].items())
            ):
                raise RuntimeError(f"Final ICON gate evidence changed: {path}")
            directory.mkdir(parents=True, exist_ok=True)
            continuation.suite.base.write_json(path, record)
        self.state["icon_gate_decisions"].setdefault(task, {})[method] = record
        if record["decision"] == "run" or keep_completed:
            return True
        name = f"{task}/{method}"
        if name not in self.state["skipped_methods"]:
            self.state["skipped_methods"].append(name)
        stage = "skipped_by_icon_gate" if record["decision"] == "skip" else "missing_gate_prerequisites"
        self.status(f"{name}/{stage}", global_step=None)
        return False


def main(argv=None):
    resume(argv, suite_class=StagedIconGatedSuite)


if __name__ == "__main__":
    main()
