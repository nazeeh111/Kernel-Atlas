"""Count the independent CPU model rerun separately from the registered bills.

Use a direct reader so the policy cannot supply its own token total. Original
replays are logical work. A repeated execution in the new meter consumes tokens
again even when the request hash has been seen in an earlier campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "traces/inference-check"


def read(path):
    return json.loads(path.read_bytes())


def key(item):
    return hashlib.sha256(
        json.dumps(
            item, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def recount(item):
    q = item["query"]
    if (
        item["status"] != "ok"
        or item["returncode"] != 0
        or key(q) != item["key"]
        or q["engine"] != "llama.cpp b13407 CPU"
        or not re.fullmatch(r"[A-U]", item["answer"])
        or json.dumps(item["answer"]) not in q["grammar"]
    ):
        raise ValueError("invalid metered proposal")

    def tokens(tag):
        found = [
            re.search(r"/\s*(\d+) tokens", line)
            for line in item["meter_log"].splitlines()
            if line.startswith("common_perf_print:")
            and line.split(":", 1)[1].strip().startswith(tag + " time")
        ]
        if len(found) != 1 or not found[0]:
            raise ValueError("missing or repeated meter")
        return int(found[0].group(1))

    n = tokens("prompt eval")
    full = tokens("samplers")
    if not n > 0 or not 1 <= full - n <= 3:
        raise ValueError("invalid sample count")
    result = {
        "input": n,
        "output_including_eos": full - n,
        "reasoning": 0,
        "total": full,
    }
    if item["usage"] != result:
        raise ValueError("receipt counter drift")
    return result


def rollup(folder):
    """Only accepts a complete set of new measurements and verified paths."""
    audit = read(folder / "completed.json")
    original = read(ROOT / "results/billing/summary.json")
    config = read(folder / "config.json")
    log = read(folder / "journal.json")
    if log["root"] != key(config) or log["empty_at_start"] is not True:
        raise ValueError("unknown campaign")
    meter = audit["journal"]
    groups = {}
    for r in audit["campaigns"]:
        group = (r["stage"], r["policy"])
        if group in groups or [p["checkpoint"] for p in r["points"]] != [4, 8, 16]:
            raise ValueError("duplicate campaign or missing checkpoint")
        groups[group] = r
    if set(groups) != {
        (p, f)
        for p in ("development", "test")
        for f in ("atlas", "minimal", "portfolio", "evolution")
    }:
        raise ValueError("incomplete rerun")
    if len(log["events"]) != meter["starts"]:
        raise ValueError("wrong start count")
    observed = Counter()
    started = []
    seen = set()
    charges = Counter()
    attempts = 0
    hits = 0
    recovered = 0
    for j, event in enumerate(log["events"]):
        digest = event["key"]
        if event["index"] != j or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("bad start")
        if event["outcome"] not in ("ok", "recovered"):
            if event["outcome"] not in ("interrupted", "failed"):
                raise ValueError("unclosed start")
            attempts += 1
            continue
        receipt = read(folder / "receipts" / (digest + ".json"))
        if (
            event["cache_hit"] != (digest in seen)
            or event["receipt"] != key(receipt)
            or receipt["key"] != digest
            or receipt["query"]["model_sha256"] != config["study"]["model"]
        ):
            raise ValueError("unbound receipt")
        if event["cache_hit"]:
            hits += 1
            continue
        if event["outcome"] == "recovered":
            recovered += 1
        if not 0 < receipt["elapsed_s"] <= event["elapsed_s"]:
            raise ValueError("truncated CPU time")
        started.append(event["elapsed_s"])
        totals = recount(receipt)
        stage = {"H100": "test", "W6600": "development"}[event["device"]]
        pair = (stage, event["policy"])
        if (
            pair not in groups
            or event["policy"] != receipt["query"]["policy"]
            or event["device"] != receipt["query"]["device"]
        ):
            raise ValueError("cost assigned to wrong campaign")
        observed[pair] += totals["total"]
        seen.add(digest)
        charges.update(totals)
    if (
        {f.stem for f in (folder / "receipts").glob("*.json")} != seen
        or len(seen) != meter["completed_distinct"]
        or charges["total"] != meter["measured_tokens"]
        or attempts != meter["failed_or_interrupted"]
        or hits != meter["cache_hits"]
        or any(c != groups[g]["points"][-1]["tokens"] for g, c in observed.items())
        or set(observed) != set(groups)
        or charges["total"] != audit["tokens"]
        or len(seen) != audit["calls"]
    ):
        raise ValueError("meter does not balance")
    if not attempts and not math.isclose(
        math.fsum(started), meter["known_start_wall_s"], abs_tol=1e-8
    ):
        raise ValueError("execution cost drift")
    if recovered > meter["recovery_events"]:
        raise ValueError("unknown recovery")
    previous = original["distinct_optimizer_receipts_including_pilots"]
    merged = {
        k: previous[k] + charges[k]
        for k in ("input", "output_including_eos", "reasoning", "total")
    }
    merged["calls"] = previous["calls"] + len(seen)
    merged["interruption_reserve"] = (
        original["interruptions"]["reserve_tokens"] + meter["token_reserve"]
    )
    merged["total_plus_reserve"] = merged["total"] + merged["interruption_reserve"]
    if merged["input"] + merged["output_including_eos"] != merged["total"]:
        raise ValueError("incorrect reasoning treatment")
    return {
        "scope": "registered measurements plus the separate CPU inference audit",
        "registered": {
            "logical_tokens_including_replays": original[
                "registered_model_tokens_and_replays"
            ],
            "logical_calls": original["registered_model_calls_and_replays"],
            "actual_including_pilots": previous,
            "unmetered_initialization": original["preflight"],
            "modeled_worker_s": original[
                "worker_s_with_archive_selection_and_diagnostics"
            ],
        },
        "audit": {
            "charges": dict(charges),
            "executions": len(seen),
            "failed_or_interrupted": attempts,
            "completed_cache_events": hits,
            "recorded_start_wall_s": meter["known_start_wall_s"],
            "development_tokens": sum(
                c for (s, _), c in observed.items() if s == "development"
            ),
            "test_tokens": sum(c for (s, _), c in observed.items() if s == "test"),
            "worker_s_if_logically_repriced": audit["worker_s_if_charged_again"],
            "identical_except_cpu_clock": audit["all_matched"],
        },
        "combined_successful_executions": merged,
        "usage_scope": "optimizer-side inference only, excluding software and manuscript development",
        "allocation_gpu_hours": None,
        "verified_physical_savings": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = rollup(args.folder)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(data["audit"], data["combined_successful_executions"])
