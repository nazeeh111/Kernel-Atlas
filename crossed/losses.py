"""Partition the exact signed suite gap by what discovery measured and offered."""

from __future__ import annotations

import math
from collections import Counter

from atlas.core import digest
from atlas.experiment import flatten
from scripts.recount import close

from . import frame as f
from .comparison import draw_view
from .criteria import winner
from .evidence import continuation, episode


def reason(a, b, seen):
    if a["speed"] == b["speed"]:
        return "tie"
    if a["speed"] > b["speed"]:
        return "faster"
    if not b["accepted"]:
        return "slower than fallback"
    if b["winner"] not in seen:
        return "not purchased"
    if not seen[b["winner"]]:
        raise ValueError("agent winner failed discovery for the same scenario")
    if a["offered"] is None:
        return "measured, no offer"
    if a["offered"] == b["winner"]:
        raise ValueError("same offer produced different scores")
    return "measured, admitted alternative" if a["accepted"] else "measured, rejected alternative"


def observations(run):
    paths = {t["task"]: t for fam in run["families"] for t in fam["tasks"]}
    out = {}
    for r in flatten(run, 16):
        t = paths[r["task"]]
        choices = {e["code"]: not e["failed"] for e in t["history"]}
        q = [e for e in t["confirmations"] if e["checkpoint"] == 16]
        if len(q) != int(bool(r["offered"])) or len(choices) != r["attempts"]:
            raise ValueError("incorrect discovery or nomination")
        out[r["task"]] = (r, choices, digest(q))
    if len(out) != 24:
        raise ValueError("partial task list")
    return out


def paired(root, points, strongest):
    results = []
    for p, s in f.DRAWS:
        group = draw_view(points, p, s)
        hindsight = winner(group)
        ours = observations(episode((p, s, f.CANDIDATE), root))
        ext = continuation(p, s, root)
        continued = {r["task"]: r for r in flatten(ext, 16)}
        extras = {x["task"]: {e["code"] for e in x["extra"]} for x in ext["logs"]}
        for m in f.AGENTS:
            other = observations(episode((p, s, m), root))
            logs = []
            for tid, (a, seen, q) in ours.items():
                b, __, w = other[tid]
                if a["offered"] == b["offered"] and q != w:
                    raise ValueError("inconsistent shared gate")
                diff = math.log(a["speed"]) - math.log(b["speed"])
                logs.append(diff)
                later = continued[tid]
                results.append(
                    dict(
                        profile=p,
                        seed=s,
                        reference=m,
                        cohort_winner=m == strongest,
                        draw_winner=m == hindsight,
                        task=tid,
                        split=a["split"],
                        category=a["category"],
                        candidate=a["winner"],
                        candidate_admitted=a["accepted"],
                        offered=a["offered"],
                        reference_choice=b["winner"],
                        reference_admitted=b["accepted"],
                        candidate_speed=a["speed"],
                        reference_speed=b["speed"],
                        delta_log_speed=diff,
                        classification=reason(a, b, seen),
                        reference_measured=b["winner"] in seen,
                        extra_purchase=b["winner"] in extras[tid],
                        continued_winner=later["winner"],
                        continued_speed=later["speed"],
                        recovered_schedule=later["winner"] == b["winner"] and b["accepted"],
                        matched_after_extension=later["speed"] >= b["speed"],
                    )
                )
            close(
                math.exp(math.fsum(logs) / 24),
                group[f.CANDIDATE]["speed"] / group[m]["speed"],
                "lost score gap",
            )
    return results


def diagnose(rows, expected):
    if len(rows) != 552 or len({(r["profile"], r["seed"], r["task"]) for r in rows}) != 552:
        raise ValueError("incomplete comparison")
    available = Counter(r["classification"] for r in rows)
    loss = [r for r in rows if r["delta_log_speed"] < 0]
    gaps = [r for r in rows if r["reference_admitted"] and not r["candidate_admitted"]]
    gains = [r for r in rows if r["candidate_admitted"] and not r["reference_admitted"]]
    ratio = math.exp(math.fsum(r["delta_log_speed"] for r in rows) / len(rows))
    close(ratio, expected["speed_ratio"], "wrong suite denominator")
    close(
        (len(gains) - len(gaps)) / len(rows),
        expected["coverage_gap"],
        "wrong admission denominator",
    )

    def explain(changed):
        return dict(
            count=len(changed),
            unmeasured=sum(
                not r["reference_measured"] and r["reference_admitted"] for r in changed
            ),
            measured=sum(r["reference_measured"] for r in changed),
            added_in_continuation=sum(r["extra_purchase"] for r in changed),
            recovered_schedule=sum(r["recovered_schedule"] for r in changed),
            matched_after_extension=sum(r["matched_after_extension"] for r in changed),
        )

    return dict(
        total=len(rows),
        classification=dict(available),
        speed_ratio=ratio,
        log_by_class={
            key: math.fsum(r["delta_log_speed"] for r in rows if r["classification"] == key)
            / len(rows)
            for key in sorted(available)
        },
        slower=explain(loss),
        lost_admissions=explain(gaps),
        new_admissions=len(gains),
    )


def compare_all(root, points, inference):
    data = paired(root, points, inference["winner"])
    results = {}
    for name in (*f.AGENTS, "per_draw"):
        cases = [
            r for r in data if (r["draw_winner"] if name == "per_draw" else r["reference"] == name)
        ]
        results[name] = diagnose(cases, inference["ratios"][name])
    return data, results
