"""Keep interrupted work separate from the identically replayable prompt bill."""

from __future__ import annotations

from atlas.archive import load_panel
from atlas.core import ROOT, read
from atlas.model import validate
from atlas.simulator import DESIGN


def bounds():
    entries = read(ROOT / "traces/recovery.json")["affected"]
    details = []
    for e in entries:
        folder = ROOT / "traces" / e["study"]
        trace = load_panel(folder / str(e["seed"]) / (e["policy"] + ".json.gz"))
        if e["study"] == "ada":
            trace = trace["run"]
        calls = [(f["op"], c) for f in trace["families"] for c in f["requests"]]
        pos = next(i for i, (_, c) in enumerate(calls) if c["key"] == e["resumed"])
        op, call = calls[pos]
        if (
            pos == 0
            or calls[pos - 1][1]["key"] != e["previous"]
            or op != e["operator"]
            or call["checkpoint"] != e["checkpoint"]
            or trace["seed"] != e["seed"]
        ):
            raise ValueError("recovery boundary changed")
        receipt = read(folder / "receipts" / (call["key"] + ".json"))
        validate(receipt["query"], receipt)
        reserve = receipt["usage"]["input"] + 3
        for index, cap in enumerate(DESIGN["checkpoints"]):
            cost = sum(
                r["tokens"] for family, r in calls if family == op and r["checkpoint"] <= cap
            )
            if cap >= e["checkpoint"]:
                cost += reserve
            if cost > DESIGN["simulation"]["token_caps_per_family"][index]:
                raise ValueError("recovery reserve exceeds family token budget")
        details.append(
            dict(
                study=e["study"],
                seed=e["seed"],
                policy=e["policy"],
                checkpoint=e["checkpoint"],
                reserve_tokens=reserve,
                charged_calls=sum(1 for _ in calls),
                logical_tokens=sum(r["tokens"] for _, r in calls),
                with_reserve=sum(r["tokens"] for _, r in calls) + reserve,
            )
        )
    return dict(affected=details, reserve_tokens=sum(d["reserve_tokens"] for d in details))
