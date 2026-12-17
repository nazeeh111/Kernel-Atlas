"""On-policy simulation repetitions using the unmodified frozen optimizer and comparator."""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.analysis import forecast_scenario
from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import ROOT, atomic, digest, file_hash, geomean, read, save
from atlas.experiment import SOURCE, point, run_epoch
from atlas.freeze import verify
from atlas.ledger import ledger
from atlas.metrics import joint, paired_bootstrap
from atlas.model import Model, validate
from atlas.search import CAPS
from atlas.simulator import DESIGN, Scenario
from scripts.report import table

PRIMARY = DESIGN["primary"]
REF = read(ROOT / "traces/development/reference.json")
SEEDS = tuple(DESIGN["scenario_seeds"])
PAIR = (PRIMARY["policy"], REF["policy"])
OTHERS = tuple(p for p in DESIGN["comparators"] if p not in PAIR)
SUBSET = {"pair": PAIR, "rest": OTHERS, "all": PAIR + OTHERS}
LOCK = ROOT / "supplements/repeats.json"


def binding():
    return dict(
        parent=verify()["root"],
        mode="exploratory on-policy repetitions",
        hash={p: file_hash(ROOT / p) for p in ("scripts/repeats.py", "supplements/repeats.md")},
        device="H100",
        seeds=list(SEEDS),
        primary=PRIMARY,
        reference=REF,
        policies=list(PAIR + OTHERS),
    )


def verify_inputs():
    equivalent(read(LOCK), binding())
    if DESIGN["target_seed"] != SEEDS[0] or len(set(SEEDS)) != 12:
        raise ValueError("different stress design")


class SharedMeter(Model):
    """Reuse only byte-identical requests while charging every logical invocation."""

    def ask(self, query):
        name = digest(query) + ".json"
        if not (self.folder / name).exists():
            for study in ("test", "supplement"):
                path = ROOT / "traces" / study / "receipts" / name
                if path.is_file():
                    validate(query, read(path))
                    atomic(self.folder / name, path.read_bytes())
                    break
        return super().ask(query)


def collect(args):
    verify_inputs()
    engine = SharedMeter(args.meter, args.llama, args.gguf)
    for seed in SEEDS[1:]:
        for mode in SUBSET[args.group]:
            run = run_epoch("H100", mode, engine, args.work, seed=seed)
            ids = receipt_check(run, engine.folder)
            validate_accounting(run)
            ledger(run, engine.folder)
            for key in ids:
                name = key + ".json"
                atomic(args.traces / "receipts" / name, (engine.folder / name).read_bytes())
            path = args.traces / str(seed) / f"{mode}.json.gz"
            if path.is_file():
                equivalent(run, load_panel(path))
            else:
                store_panel(path, run)
            print(seed, mode, "complete", len(ids), "logical calls", flush=True)


def run_for(folder, mode, seed, full=False, work=None):
    p = folder / str(seed)
    original = seed == SEEDS[0]
    if original:
        folder = p = ROOT / "traces/test"
    data = load_panel(p / f"{mode}.json.gz")
    if (data["kind"], data["policy"], data["seed"], data["device"]) != (
        "simulation",
        mode,
        seed,
        "H100",
    ):
        raise ValueError("wrong episode")
    engine = Model(folder / "receipts")
    ids = receipt_check(data, engine.folder)
    validate_accounting(data)
    ledger(data, engine.folder)
    if full:
        fresh = run_epoch("H100", mode, engine, work, seed=seed, resume=False)
        equivalent(data, fresh)
    return data, ids if not original else set()


def summary_block(pairs):
    ratios = [math.log(a["speed"] / b["speed"]) for a, b in pairs]
    diffs = [a["coverage"] - b["coverage"] for a, b in pairs]
    cases = [joint(a, b) for a, b in pairs]
    cold = [joint(dict(a, gpu_seconds=a["gpu_seconds"] + a["source_seconds"]), b) for a, b in pairs]

    def cost(key):
        numerator = sum(a[key] for a, _ in pairs)
        denominator = sum(b[key] for _, b in pairs)
        return numerator / denominator if denominator else None

    return dict(
        n=len(pairs),
        speed_ratio=math.exp(st.fmean(ratios)),
        speed_ci=list(map(math.exp, paired_bootstrap(ratios))),
        coverage_difference=st.fmean(diffs),
        coverage_ci=paired_bootstrap(diffs),
        gpu_ratio=cost("gpu_seconds"),
        token_ratio=cost("tokens"),
        outcomes={name: sum(c[name] for c in cases) for name in cases[0]},
        joint_cold=sum(c["pass"] for c in cold),
        both_budgets=sum(c["half_gpu"] and c["half_tokens"] for c in cases),
        quality=sum(c["speed"] and c["coverage"] for c in cases),
    )


def aggregate(entries):
    def rows(mode, cap):
        return [episode["rows"][mode, cap] for episode in entries]

    main = rows(PRIMARY["policy"], PRIMARY["checkpoint"])
    reference = rows(REF["policy"], REF["checkpoint"])
    ratios = {}
    aggregate_points = []
    for mode, cap in entries[0]["rows"]:
        values = rows(mode, cap)
        if cap in (PRIMARY["checkpoint"], REF["checkpoint"]):
            ratios[mode + "-" + str(cap)] = summary_block(list(zip(main, values, strict=True)))
        aggregate_points.append(
            dict(
                policy=mode,
                checkpoint=cap,
                speed=geomean(r["speed"] for r in values),
                coverage=st.fmean(r["coverage"] for r in values),
                gpu_seconds=st.fmean(r["gpu_seconds"] for r in values),
                tokens=st.fmean(r["tokens"] for r in values),
                failures=st.fmean(r["failed"] for r in values),
                accepted=sum(r["accepted"] for r in values),
            )
        )
    probes = [e["probe_delta"] for e in entries]
    return dict(
        seeds=[e["seed"] for e in entries],
        summary=summary_block(list(zip(main, reference, strict=True))),
        all_points=aggregate_points,
        comparisons=ratios,
        probe_delta=dict(
            mean=st.fmean(probes), ci=paired_bootstrap(probes), improved=sum(v < 0 for v in probes)
        ),
    )


def report(args):
    verify_inputs()
    entries, points, needed, outcomes = [], [], set(), []
    source = load_panel(SOURCE)
    for seed in SEEDS:
        by_name = {}
        for mode in SUBSET[args.group]:
            run, ids = run_for(args.traces, mode, seed, args.full, args.work)
            needed.update(ids)
            for cap in CAPS:
                data = point(run, cap)
                by_name[mode, cap] = data
                points.append(dict(seed=seed, **data))
        a, b = (by_name[p["policy"], p["checkpoint"]] for p in [PRIMARY, REF])
        sc = Scenario("H100", seed, source["calibration"])
        forecast = forecast_scenario(sc, source)["summary"]
        delta = forecast["probes_minus_specs"]["delta"]
        if delta is None:
            raise ValueError("missing prediction labels")
        entries.append(dict(seed=seed, rows=by_name, probe_delta=delta))
        outcomes.append(
            dict(
                seed=seed,
                atlas_speed=a["speed"],
                reference_speed=b["speed"],
                atlas_accepted=a["accepted"],
                reference_accepted=b["accepted"],
                atlas_gpu_seconds=a["gpu_seconds"],
                reference_gpu_seconds=b["gpu_seconds"],
                atlas_tokens=a["tokens"],
                reference_tokens=b["tokens"],
                probe_delta=delta,
                **joint(a, b),
            )
        )
        print("checked", seed, flush=True)
    if args.group == "all" and needed != {
        p.stem for p in (args.traces / "receipts").glob("*.json")
    }:
        raise ValueError("receipt coverage mismatch")
    result = dict(
        mode="post-freeze on-policy sensitivity",
        lock=file_hash(LOCK),
        original_and_additional=aggregate(entries),
        additional_only=aggregate(entries[1:]),
        seeds=outcomes,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "adaptive.json", result)
    table(args.out / "points.csv", points)
    table(args.out / "outcomes.csv", outcomes)
    print(result["additional_only"]["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bind")
    for name in ("collect", "report"):
        p = sub.add_parser(name)
        p.add_argument("--traces", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        if name == "collect":
            p.add_argument("--group", choices=list(SUBSET), default="all")
            p.add_argument("--meter", type=Path, required=True)
            p.add_argument("--llama")
            p.add_argument("--gguf")
        else:
            p.add_argument("--group", choices=["all", "pair"], default="all")
            p.add_argument("--full", action="store_true")
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "bind":
        if LOCK.exists():
            raise ValueError("repetitions already bound")
        save(LOCK, binding())
    elif args.cmd == "collect":
        collect(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
