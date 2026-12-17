"""Construct the source-only design and issue cross-fitted predictions.

The forecast path takes cost-free metadata and a callback supplying individual
calibration labels. It does not accept a target timing table or scoring keys.
"""

from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass

from atlas.archive import descriptor
from atlas.policy import Arm, Device, Label, Posterior, Prior, select_probes

from .panels import BANK, CUT, FAMILIES, PER, SOURCES, START, TARGET, positive

HARDWARE = {
    "RTX_3060_laptop": (192, 3840),
    "RTX_3090": (384, 10496),
    "RTX_2080_Ti": (352, 4352),
}
CONDITIONS = ("familiar", "withheld")
ESTIMATORS = ("source", "specs", "fixed", "greedy", *SOURCES)
PROBES = 6


def device(name):
    width, cores = HARDWARE[name]
    # Equal assumed transfer and core clocks. Only dimensionless ratios of
    # bus widths and core counts enter the existing descriptor distance.
    return Device(name, "NVIDIA", width * 14 / 8, cores * 2 * 1.5 / 1000, 32)


def prefix(row):
    ys = row["times_ms"][:CUT]
    if len(ys) != CUT or not positive(row["time_ms"]) or not all(positive(x) for x in ys):
        return None
    return st.median(ys)


def bank(medians):
    if len(medians) != BANK:
        raise ValueError("incomplete reference selection")
    return min(
        (i for i, t in enumerate(medians) if t is not None), key=medians.__getitem__, default=None
    )


def gain(base, sample):
    if base is None or sample is None:
        return None
    return math.log(base / sample)


def features(meta, j):
    family = meta["family"]
    if family != "pnpoly":
        return descriptor(meta, j)
    fields = dict(zip(meta["params"], map(int, meta["keys"][j].split(",")), strict=True))
    extra = tuple(float(fields["between_method"] == i) for i in range(4)) + tuple(
        float(fields["use_method"] == i) for i in range(3)
    )
    return Arm(
        family,
        family,
        "geometry",
        f"c{j:03d}",
        math.log2(meta["shape"]),
        0.0,
        0.0,
        math.log2(fields["block_size_x"]),
        math.log2(fields["tile_size"]),
        0.0,
        extra,
    )


@dataclass
class Design:
    index: int
    arms: dict
    training: dict


def design(tables, index):
    offset = index * PER
    candidates = {}
    data = {device(d): {} for d in SOURCES}
    for f in FAMILIES:
        source = tables[SOURCES[0], f]
        metadata = {k: source[k] for k in ("family", "params", "shape")}
        metadata["keys"] = source["keys"][offset : offset + PER]
        candidates[f] = [features(metadata, j) for j in range(PER)]
        for d in SOURCES:
            samples = [prefix(r) for r in tables[d, f]["rows"][offset : offset + PER]]
            b = bank(samples[:BANK])
            if b is None:
                raise ValueError("source reference bank failure")
            targets = []
            for j in range(BANK, PER):
                label = gain(samples[b], samples[j])
                targets.append(Label(candidates[f][j], -2.0 if label is None else label))
            data[device(d)][f] = targets
    return Design(index, candidates, data)


def layout(plan, family, condition):
    if condition not in CONDITIONS or family not in FAMILIES:
        raise ValueError("bad fold")
    data = {
        d: [r for f in FAMILIES if f != family or condition == "familiar" for r in by_op[f]]
        for d, by_op in plan.training.items()
    }
    others = [f for f in FAMILIES if f != family]
    src = Prior(data, device(TARGET), "source")
    spec = Prior(data, device(TARGET))
    pool = [a for f in others for a in plan.arms[f][BANK:START]]
    anchors = {
        "greedy": select_probes(spec, pool, PROBES),
        "fixed": [a for f in others for a in plan.arms[f][BANK : BANK + PROBES // 2]],
    }
    return src, spec, anchors


def ids(arms):
    return [(a.family, int(a.code[1:])) for a in arms]


def forecast(plan, family, condition, purchase):
    src, spec, anchors = layout(plan, family, condition)
    purchased = {}
    updates = {}
    for strategy, selected in anchors.items():
        indices = ids(selected)
        if len(set(indices)) != PROBES or any(
            f == family or not BANK <= j < START for f, j in indices
        ):
            raise ValueError("invalid cross-fit design")
        events = []
        for f, j in indices:
            events.append(dict(family=f, index=j, label=purchase(f, j)))
        purchased[strategy] = events
        updates[strategy] = Posterior(
            spec,
            [
                Label(a, e["label"])
                for a, e in zip(selected, events, strict=True)
                if e["label"] is not None
            ],
        )
    per_device = {
        d.name: Prior({d: rows}, device(TARGET), "source") for d, rows in src.sources.items()
    }
    preds = []
    for j in range(START, PER):
        a = plan.arms[family][j]
        row = dict(index=j, source=src(a)[0], specs=spec(a)[0])
        row.update({k: p.predict(a)[0] for k, p in updates.items()})
        row.update({k: p(a)[0] for k, p in per_device.items()})
        preds.append(row)
    return dict(
        panel=plan.index, family=family, condition=condition, probes=purchased, predictions=preds
    )
