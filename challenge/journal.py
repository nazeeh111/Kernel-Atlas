"""Durable inference-start ledger. Cache hits and restarts do not erase work."""

from __future__ import annotations

import math
import time
from collections import Counter
from datetime import datetime, timezone

from atlas.core import digest, read, save
from atlas.metrics import numeric
from atlas.model import Model, validate


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class LoggedModel(Model):
    """One serial producer per meter. Persist the start before invoking the engine."""

    def __init__(self, folder, executable, weights, journal, lock):
        super().__init__(folder, executable, weights)
        self.journal = journal
        self.lock = lock
        self.context = None
        if journal.is_file():
            self.log = read(journal)
            if self.log["root"] != lock:
                raise ValueError("different experiment")
        else:
            if any(self.folder.glob("*.json")):
                raise ValueError("a fresh measurement requires an empty meter")
            self.log = dict(root=lock, empty_at_start=True, events=[])
            save(journal, self.log)
        rows = self.log["events"]
        if rows:
            self.recover(rows[-1])

    def recover(self, event):
        path = self.folder / (event["key"] + ".json")
        if event["outcome"] == "running":
            event.update(outcome="interrupted", elapsed_s=None)
            if path.is_file():
                saved = read(path)
                if saved["status"] == "ok":
                    validate(saved["query"], saved)
                    event.update(
                        outcome="recovered", receipt=digest(saved), elapsed_s=saved["elapsed_s"]
                    )
            save(self.journal, self.log)
        if event["outcome"] in ("failed", "interrupted") and path.is_file():
            if read(path)["status"] != "ok":
                failed = self.folder / "failed"
                failed.mkdir(exist_ok=True, parents=True)
                dest = failed / f"{event['index']}-{path.name}"
                if dest.exists():
                    raise ValueError("unresolved failure record")
                path.replace(dest)

    def ask(self, query):
        if not self.context or query["device"] != self.context[0]:
            raise ValueError("missing model billing context")
        key = digest(query)
        hit = (self.folder / (key + ".json")).is_file()
        rows = self.log["events"]
        device, seed, mode = self.context
        e = dict(
            index=len(rows),
            device=device,
            seed=seed,
            policy=mode,
            key=key,
            cache_hit=hit,
            started=utc(),
            outcome="running",
        )
        rows.append(e)
        save(self.journal, self.log)
        start = time.monotonic()
        try:
            code, r = super().ask(query)
        except BaseException as problem:
            e.update(
                outcome="failed",
                error_type=type(problem).__name__,
                elapsed_s=time.monotonic() - start,
            )
            save(self.journal, self.log)
            raise
        e.update(outcome="ok", receipt=digest(r), elapsed_s=time.monotonic() - start)
        save(self.journal, self.log)
        return code, r


def reconcile(log, root, receipts, expected):
    """Check every request in context. Reserve a maximal decode on any unknown start."""
    if log["root"] != root or log["empty_at_start"] is not True or not expected:
        raise ValueError("missing execution history")
    completed = set()
    covered = Counter()
    starts, hits, attempted, unresolved, recovered = 0, 0, 0, 0, 0
    duration = []
    successful_tokens = 0
    exposure = []
    for i, event in enumerate(log["events"]):
        key = event["key"]
        identity = (event["device"], event["seed"], event["policy"], key)
        if event["index"] != i or identity not in expected or type(event["cache_hit"]) is not bool:
            raise ValueError("unknown or reordered start")
        stamp = datetime.fromisoformat(event["started"])
        if stamp.tzinfo is None:
            raise ValueError("timestamp without zone")
        receipt = read(receipts / (key + ".json"))
        validate(receipt["query"], receipt)
        if key != receipt["key"] or receipt["query"]["device"] != event["device"]:
            raise ValueError("incorrect model call")
        if event["cache_hit"] != (key in completed):
            raise ValueError("unexplained cache entry or duplicate start")
        outcome = event["outcome"]
        elapsed = event.get("elapsed_s")
        if not event["cache_hit"]:
            starts += 1
        else:
            hits += 1
        if outcome not in ("ok", "recovered", "failed", "interrupted"):
            raise ValueError("incomplete attempt")
        if outcome in ("recovered", "interrupted"):
            recovered += 1
        if elapsed is None:
            if outcome != "interrupted":
                raise ValueError("missing elapsed time")
            unresolved += 1
        elif not numeric(elapsed) or elapsed < 0:
            raise ValueError("invalid elapsed time")
        elif not event["cache_hit"]:
            duration.append(elapsed)
        if outcome in ("ok", "recovered"):
            if event["receipt"] != digest(receipt):
                raise ValueError("receipt content changed")
            if not event["cache_hit"]:
                if elapsed < receipt["elapsed_s"]:
                    raise ValueError("truncated generation time")
                successful_tokens += receipt["usage"]["total"]
            completed.add(key)
            covered[identity] += 1
        else:
            attempted += 1
            if not event["cache_hit"]:
                exposure.append(
                    dict(
                        index=i,
                        seed=event["seed"],
                        policy=event["policy"],
                        key=key,
                        reserve=receipt["usage"]["input"] + 3,
                    )
                )
    if (
        set(covered) != set(expected)
        or completed != {r.stem for r in receipts.glob("*.json")}
        or any(covered[x] < n for x, n in Counter(expected).items())
    ):
        raise ValueError("journal and committed requests differ")
    return dict(
        starts=starts,
        cache_hits=hits,
        completed_distinct=len(completed),
        measured_tokens=successful_tokens,
        failed_or_interrupted=attempted,
        recovery_events=recovered,
        known_start_wall_s=math.fsum(duration),
        missing_runtime=unresolved,
        token_reserve=sum(x["reserve"] for x in exposure),
        exposure=exposure,
        calls_replayed_after_restart=sum(covered.values()) - len(expected),
    )
