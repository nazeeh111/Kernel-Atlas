"""Bind the complete matrix to raw timing, compiler and model receipts."""

from __future__ import annotations

import argparse
import math
from collections import Counter

from atlas.analysis import application
from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent
from atlas.core import ROOT, SCHEDULES, digest
from atlas.experiment import flatten
from challenge.continuation import evaluate
from challenge.runs import checked, read_episode, register, stats
from followup.experiment import BILLING, registered
from scripts import recount
from stability import inputs as previous

from . import frame as f
from . import readback
from .collect import scenario

AUDIT = f.TRACES / "continuation"


def episode(cell, root):
    profile, seed, mode = cell
    parent, path, device = f.locate(*cell)
    if f.missing(*cell):
        return read_episode(path, root)
    saved = load_panel(path)
    run = saved.get("run", saved)
    if "run" in saved and saved["digest"] != digest(run):
        raise ValueError("archived run changed")
    expected = "supplemental simulation" if parent.name == "supplement" else "simulation"
    if (run["device"], run["seed"], run["policy"], run["kind"]) != (device, seed, mode, expected):
        raise ValueError("episode identity mismatch")
    return run


def continuation_path(profile, seed):
    _, _, device = f.locate(profile, seed, f.CANDIDATE)
    name = f"{device}-{seed}.json.gz"
    if profile in f.PROFILES[2:]:
        return ROOT / "results/challenge/continuation" / name
    return AUDIT / name


def continuation(profile, seed, root, *, save_new=False, replay=False):
    path = continuation_path(profile, seed)
    cell = profile, seed, f.CANDIDATE
    new = f.missing(*cell)
    if not path.exists() and (not save_new or not new):
        raise ValueError("missing audit " + path.name)
    generated = None
    if not path.exists() or replay:
        run = episode(cell, root)
        generated = evaluate(run, scenario(*cell))
    if not path.exists():
        store_panel(path, dict(lock=root, run=generated, digest=digest(generated)))
    ext = read_episode(path, root) if new else load_panel(path)
    if generated is not None:
        equivalent(ext, generated)
    return ext


def audit_stops(root, *, save_new=False, replay=False):
    results = []
    with registered(), register():
        for p, seed in f.DRAWS:
            ext = continuation(p, seed, root, save_new=save_new, replay=replay)
            # Check all extensions against the original discovery prefix.
            original = episode((p, seed, f.CANDIDATE), root)
            device = original["device"]
            old = {t["task"]: t for fam in original["families"] for t in fam["tasks"]}
            if [x["task"] for x in ext["logs"]] != list(old):
                raise ValueError("incomplete continuation")
            extra = []
            for x in ext["logs"]:
                trials = [*old[x["task"]]["history"], *x["extra"]]
                codes = {t["code"] for t in trials}
                if (
                    len(trials) != 16
                    or len(codes) != 16
                    or not codes <= SCHEDULES.keys()
                    or any(t["task"] != x["task"] for t in trials)
                ):
                    raise ValueError("continuation changed the purchased prefix")
                extra.extend(recount.discovery(t, device, seed, "search") for t in x["extra"])
                q = x["confirmation"]
                if q:
                    if q["code"] not in {t["code"] for t in trials if not t["failed"]}:
                        raise ValueError("unmeasured continued offer")
                    # The diagnostic uses the same cap-16 gate. Some raw gates carry no cap field.
                    _, _, price = recount.gate(dict(q, checkpoint=16), device, seed)
                    extra.append(price)
            info = ext["summary"]
            recount.close(math.fsum(extra), info["audit_worker_s"], "stopping audit cost mismatch")
            if (
                info["primary"]["accepted"] + info["newly_accepted"] - info["lost"]
                != info["continued"]["accepted"]
            ):
                raise ValueError("unreconciled changes")
            item = dict(
                profile=p,
                seed=seed,
                primary_speed=info["primary"]["speed"],
                continued_speed=info["continued"]["speed"],
                primary_admissions=info["primary"]["accepted"],
                continued_admissions=info["continued"]["accepted"],
            )
            results.append(
                dict(item, **{k: v for k, v in info.items() if k not in ("primary", "continued")})
            )
            print("Continuation", p, seed, "checked", flush=True)
    if set(AUDIT.glob("*.json.gz")) != {
        continuation_path(p, s) for p, s in f.DRAWS if p in f.PROFILES[:2]
    }:
        raise ValueError("unexpected stopping audit")
    return results


def offers(run, cap):
    rows = flatten(run, cap)
    if [r["task"] for r in rows] != list(previous.TASKS):
        raise ValueError("incomplete submission opportunity set")
    for row in rows:
        if row["offered"] is not None:
            previous.offer_key(row["task"], row["offered"])
            yield row["task"], row["offered"], row["accepted"]
        elif row["accepted"]:
            raise ValueError("unsubmitted acceptance")


def jobs(root):
    """Deduplicate within a checkpoint. Keep rejections and continuation offers."""
    programs = {c: set() for c in f.CAPS}
    totals = Counter()
    for profile, seed in f.DRAWS:
        for mode in (*f.MODES, "continued"):
            main = mode != "continued"
            run = (
                episode((profile, seed, mode), root) if main else continuation(profile, seed, root)
            )
            for cap in f.CAPS if main else (16,):
                for task, code, accepted in offers(run, cap):
                    programs[cap].add((task, code))
                    totals[cap, main, accepted] += 1
    return {cap: sorted(pairs) for cap, pairs in programs.items()}, [
        dict(checkpoint=cap, search=main, accepted=status, offers=totals[cap, main, status])
        for cap in f.CAPS
        for main in ((True, False) if cap == 16 else (True,))
        for status in (True, False)
    ]


def audit_points(root):
    """One group in memory at a time. Verify every decision from its raw events."""
    historical = {
        (r["profile"], int(r["seed"]), r["policy"], int(r["cap"])): r
        for r in previous.table(previous.POINTS)
        if r["archive"] == "available"
    }
    from .comparison import same_decisions

    table = {}
    raw = {}
    decisions = []
    applications = []
    for profile, seed in f.DRAWS:
        for mode in f.MODES:
            cell = profile, seed, mode
            parent, _, device = f.locate(*cell)
            run = episode(cell, root)
            checked(dict(run, kind="simulation"), device, seed, mode, parent / "receipts")
            estimates = readback.price(run, parent)
            meta = dict(profile=profile, seed=seed, additional=f.missing(*cell))
            for cap in f.CAPS:
                key = (*cell, cap)
                point = dict(meta, **stats(run, cap), offers=sum(1 for _ in offers(run, cap)))
                readback.check(estimates[cap], point)
                if not point["additional"]:
                    old = historical.pop(key)
                    for label, field in (
                        ("speed", "speed"),
                        ("first_result_s", "marginal_first_seconds"),
                        ("admissions", "accepted"),
                        ("attempts", "attempts"),
                        ("failures", "failed"),
                        ("gpu_seconds", "gpu_seconds"),
                        ("tokens", "tokens"),
                    ):
                        recount.close(
                            float(old[label]), point[field], "mismatch with parent " + label
                        )
                table[key] = point
                raw[key] = dict(point, **estimates[cap])
                if cap == 16:
                    decisions.extend(
                        dict(profile=profile, seed=seed, policy=mode, **row)
                        for row in flatten(run, cap)
                    )
            if mode == f.CANDIDATE or mode in f.AGENTS:
                app = application(dict(run, policy=BILLING.get(mode, mode)), scenario(*cell), 16)
                if app["target"]["upfront_s"] != table[(*cell, 16)]["gpu_seconds"]:
                    raise ValueError("incorrect application bill")
                applications.append(dict(meta, policy=mode, **app))
        print("Repriced", profile, seed, len(table), "points", flush=True)
    if historical or len(table) != 1173 or len(decisions) != 9384 or len(applications) != 115:
        raise ValueError("partial matrix")
    same_decisions(table, raw)
    return table, decisions, applications


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--save-new",
        action="store_true",
        help="store absent stopping audits after the 15 new transfer decisions",
    )
    p.add_argument(
        "--replay",
        action="store_true",
        help="regenerate all 23 continuations against the raw trials",
    )
    args = p.parse_args()
    rows = audit_stops(f.check(), save_new=args.save_new, replay=args.replay)
    print(len(rows), "continuations checked")
