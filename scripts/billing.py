"""Cross-check apparent savings against separate worker and inference ledgers.

One episode is a single (policy, scenario, seed). Intermediate checkpoint bills
are cumulative. Add the last point once, never all three cumulative totals.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import load_panel
from atlas.checks import equivalent, receipt_check, validate_accounting
from atlas.core import ROOT, digest, read, save
from atlas.experiment import SOURCE, source_cost
from atlas.freeze import verify
from atlas.ledger import ledger
from atlas.model import QWEN, validate
from atlas.policy import arms
from atlas.simulator import DESIGN, Scenario, load_tasks
from followup.audit import preparation
from followup.experiment import BILLING, MODES, SEEDS, SELECTION, stats
from scripts.recovery import bounds as reserve
from scripts.report import table
from scripts.strategies import METHODS

BASE = ROOT / "traces"


def stress_bill():
    """Charge post-selection stress tests outside the optimizer comparisons."""
    summary = read(ROOT / "results/test/scenario.json")
    source = load_panel(SOURCE)
    selection = summary["primary_rows"] + summary["reference_rows"]
    tasks = {t.id: t for t in load_tasks("test")}
    fees = []
    failed = 0
    for seed in DESIGN["scenario_seeds"]:
        for factor in DESIGN["simulation"]["incumbent_factors"]:
            sc = Scenario("H100", seed, source["calibration"], factor)
            for row in selection:
                if row["offered"] is None:
                    continue
                code = row["offered"]
                task = tasks[row["task"]]
                if sc.invalid(task, code):
                    failed += 1
                    fees.append(sc.compile_seconds(task, code, "search"))
                else:
                    choice = next(a for a in arms(task) if a.code == code)
                    fees.append(sc.finalist(task, choice, row["checkpoint"])["gpu_seconds"])
    return dict(proposals=len(fees), charge_s=math.fsum(fees), invalid=failed)


def applications():
    """Sensitivity to graph fusion, archive reuse and the cost of the host model."""
    summary = read(BASE / "clean/payback.json")["modeled_application"]
    primary = read(ROOT / "results/test/scenario.json")["primary"]
    rows = []
    for uses in (1, 10, 13, 100, None):
        for cpu_equivalence in (0, 1):
            for fusion in (0, 0.01, 0.02, 0.03):
                fixed = primary["gpu_seconds"]
                archive = primary["source_seconds"] / uses if uses else 0
                host = primary["inference_wall_s"] * cpu_equivalence
                saving = summary["before_us"] * (1 - fusion) - summary["after_us"]
                cost = fixed + archive + host
                count = math.ceil(1e6 * cost / saving) if saving > 0 else None
                if not cpu_equivalence and not fusion and uses in (1, None):
                    reference = summary["cold" if uses else "target"]
                    equivalent(count, reference["calls"])
                rows.append(
                    dict(
                        archive_suites=uses or "existing",
                        worker_s_per_host_s=cpu_equivalence,
                        fusion_fraction=fusion,
                        saving_us=saving,
                        worker_equivalent_s=cost,
                        calls=count,
                    )
                )
    return rows


def episodes(all_studies):
    for study in ("development", "test", "supplement"):
        folder = BASE / study
        for name in METHODS if study == "supplement" else DESIGN["comparators"]:
            yield study, load_panel(folder / f"{name}.json.gz"), folder / "receipts"
    if all_studies:
        for seed in DESIGN["scenario_seeds"][1:]:
            for name in DESIGN["comparators"]:
                parent = BASE / "adaptive"
                run = load_panel(parent / str(seed) / f"{name}.json.gz")
                if run["seed"] != seed or run["policy"] != name:
                    raise ValueError("changed adaptive cohort")
                yield "adaptive", run, parent / "receipts"
        for seed in SEEDS:
            for name in MODES:
                parent = BASE / "ada"
                doc = load_panel(parent / str(seed) / f"{name}.json.gz")
                run = doc["run"]
                if digest(run) != doc["digest"] or run["seed"] != seed or run["policy"] != name:
                    raise ValueError("changed follow-up cohort")
                yield "ada", run, parent / "receipts"
        from challenge.runs import MODES as FINAL_MODES
        from challenge.runs import PAIRS, read_episode
        from challenge.seal import check as final_check

        parent = BASE / "challenge"
        binding = final_check()["root"]
        for device, seed in PAIRS:
            for mode in FINAL_MODES:
                run = read_episode(parent / device / str(seed) / f"{mode}.json.gz", binding)
                if (run["device"], run["seed"], run["policy"]) != (device, seed, mode):
                    raise ValueError("different terminal episode")
                yield "challenge_" + device, run, parent / "receipts"


def accounting(all_studies=True):
    verify()
    unique = {}
    counts, charges, rows = {}, [], []
    prep = read(BASE / "preparation/summary.json")
    pilots = load_panel(BASE / "preparation/pilot-only.json.gz")
    for entry in pilots:
        validate(entry["query"], entry)
        unique[digest(entry)] = entry
    if sum(r["usage"]["total"] for r in unique.values()) != prep["pilot_only_tokens"]:
        raise ValueError("pilot meter changed")
    grammar = prep["grammar_smoke"]
    for key, field in (("samplers", "total"), ("prompt eval", "input")):
        found = re.findall(
            r"common_perf_print:\s+" + key + r" time\s*=\s*[\d.]+ ms /\s*(\d+) tokens",
            prep["grammar_smoke_meter"],
        )
        if found != [str(grammar[field])]:
            raise ValueError("smoke meter changed")
    if grammar["input"] + grammar["output_including_eos"] != grammar["total"]:
        raise ValueError("incomplete smoke meter")
    for study, trial, folder in episodes(all_studies):
        name = trial["policy"]
        bill = dict(trial, policy=BILLING.get(name, name))
        validate_accounting(bill)
        ids = receipt_check(bill, folder)
        totals = Counter()
        calls = Counter()
        for e in ledger(bill, folder):
            totals[e["kind"]] += e["modeled_gpu_seconds"]
            if e["failed"]:
                totals["failed_s"] += e["modeled_gpu_seconds"]
            if e["kind"] == "proposal":
                calls["input"] += e["input_tokens"]
                calls["sampled"] += e["sampled_including_eos"]
                calls["reasoning"] += e["reasoning_in_sampled"]
        for key in ids:
            entry = read(folder / (key + ".json"))
            if entry["query"]["model_sha256"] != QWEN:
                raise ValueError("model changed")
            unique[digest(entry)] = entry
        prices = stats
        if study.startswith("challenge_"):
            from challenge.runs import stats as challenge_stats

            prices = challenge_stats
        final = prices(trial, 16)
        if calls["input"] + calls["sampled"] != final["tokens"] or len(ids) != final["model_calls"]:
            raise ValueError("usage does not balance")
        for cap in DESIGN["checkpoints"]:
            p = prices(trial, cap)
            rows.append(
                dict(
                    study=study,
                    device=trial["device"],
                    seed=trial["seed"],
                    policy=name,
                    cap=cap,
                    worker_s=p["gpu_seconds"],
                    source_s=p["source_seconds"],
                    first_task_line_s=p["first_task_attributed_s"],
                    first_ready_s=p["marginal_first_seconds"],
                    first_ready_cold_s=p["cold_first_seconds"],
                    first_tokens=p["first_tokens"],
                    tokens=p["tokens"],
                    calls=p["model_calls"],
                    inference_wall_s=p["inference_wall_s"],
                    attempts=p["attempts"],
                    failed=p["failed"],
                    speed=p["speed"],
                    coverage=p["coverage"],
                )
            )
        charges.append(
            dict(
                study=study,
                seed=trial["seed"],
                policy=name,
                workers_s=final["gpu_seconds"],
                failure_component_s=totals["failed_s"],
                confirm_s=totals["confirm_and_score"],
                probe_setup_s=totals["probe_references"],
                reference_setup_s=totals["references"],
                failures=final["failed"],
                inputs=calls["input"],
                sampled=calls["sampled"],
                reasoning_in_sampled=calls["reasoning"],
                tokens=final["tokens"],
                calls=final["model_calls"],
                inference_wall_s=final["inference_wall_s"],
            )
        )
    for key in sorted({entry["study"] for entry in charges}):
        group = [c for c in charges if c["study"] == key]
        counts[key] = dict(
            policies=len(group),
            **{
                field: sum(r[field] for r in group)
                for field in group[0]
                if field not in ("study", "seed", "policy")
            },
        )
    distinct = {k: sum(item["usage"][k] for item in unique.values()) + grammar[k] for k in grammar}
    distinct["calls"] = len(unique) + 1
    distinct["wall_s_excluding_grammar"] = math.fsum(r["elapsed_s"] for r in unique.values())
    if distinct["total"] != distinct["input"] + distinct["output_including_eos"]:
        raise ValueError("duplicated reasoning or end marker")
    archive = load_panel(SOURCE)
    info = dict(
        scope="all" if all_studies else "development, primary and supplementary adapters",
        logical_final_bills=counts,
        distinct_optimizer_receipts_including_pilots=distinct,
        shared_archive=dict(
            worker_s=source_cost(archive),
            trials=len(archive["rows"]),
            failed=sum(r["failed"] for r in archive["rows"]),
        ),
        grammar_smoke=grammar,
        additional_pilot_tokens=prep["pilot_only_tokens"],
        preflight=prep["initialization_failure"],
        extra_fixed_program_stress=stress_bill(),
        common_block_retiming_s=read(ROOT / "results/diagnostics/retime.json")["extra_worker_s"],
    )
    if all_studies:
        info["interruptions"] = recovery = reserve()
        info["optimizer_tokens_with_reserve"] = distinct["total"] + recovery["reserve_tokens"]
        info["additional_plan_selection"] = preparation(SELECTION)
        ada = read(ROOT / "results/ada/study.json")
        info["followup_continuation_worker_s"] = math.fsum(
            e["diagnostics"]["audit_worker_s"] for e in ada["episodes"]
        )
        terminal = read(ROOT / "results/challenge/study.json")
        meter = terminal["billing"]
        info["terminal_journal"] = meter["journal"]
        info["optimizer_tokens_with_reserve"] += meter["journal"]["token_reserve"]
        info["extra_development_checks_s"] = read(BASE / "preparation/continuations/summary.json")[
            "extra_worker_s"
        ]
        cross = [r for r in charges if r["study"].startswith("challenge_")]
        equivalent(math.fsum(e["workers_s"] for e in cross), meter["all_target_worker_s"])
        equivalent(sum(e["tokens"] for e in cross), meter["logical_tokens"])
        equivalent(sum(e["failures"] for e in cross), meter["failed_trials"])
        info["terminal_selection"] = read(BASE / "challenge/development/selected.json")["worker_s"]
        info["terminal_continuation_worker_s"] = meter["audit_worker_s"]
        info["all_logical_policy_worker_s"] = math.fsum(e["workers_s"] for e in charges)
        info["worker_s_with_archive_selection_and_diagnostics"] = math.fsum(
            (
                info["all_logical_policy_worker_s"],
                info["shared_archive"]["worker_s"],
                info["extra_fixed_program_stress"]["charge_s"],
                info["common_block_retiming_s"],
                info["additional_plan_selection"]["development_s"],
                info["followup_continuation_worker_s"],
                info["extra_development_checks_s"],
                info["terminal_selection"],
                info["terminal_continuation_worker_s"],
            )
        )
        info["registered_model_calls_and_replays"] = sum(r["calls"] for r in charges)
        info["registered_model_tokens_and_replays"] = sum(r["tokens"] for r in charges)
        info["recorded_lookup_proxy"] = read(ROOT / "results/replication/report.json")["bill"]
    return info, charges, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--core", action="store_true", help="only the initial comparison and diagnostics"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, bills, prefixes = accounting(not args.core)
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out / "bills.csv", bills)
    table(args.out / "checkpoints.csv", prefixes)
    table(args.out / "application.csv", applications())
    save(args.out / "summary.json", summary)
    print(summary["distinct_optimizer_receipts_including_pilots"])
