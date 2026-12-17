"""Supplemental strategy adapters. Only a discovery callback is exposed to search."""

from __future__ import annotations

import os
import random
import statistics
import sys
from pathlib import Path
from types import ModuleType

from atlas.core import ROOT, SCHEDULES, Schedule, read
from atlas.model import request
from atlas.search import CAPS
from scripts.strategy_sources import verify


def activate(root):
    if os.environ.get("PYTHONHASHSEED") != "0" or not sys.dont_write_bytecode:
        raise ValueError("run with PYTHONHASHSEED=0 and python -B")
    root = Path(root).resolve()
    verify(root, read(ROOT / "supplements/modules.json"))
    sys.path.insert(0, str(root))

    # ProgramDatabase imports an optional, unused embedding provider in its
    # constructor even with embedding_model=None. Disable it explicitly.
    # No fake embedding or LLM response is supplied by this guard.
    class NoEmbeddings:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("external embeddings are disabled")

    blocked = ModuleType("openevolve.embedding")
    blocked.EmbeddingClient = NoEmbeddings
    sys.modules["openevolve.embedding"] = blocked
    import numpy
    from kernel_tuner.strategies import greedy_mls
    from openevolve import database

    if numpy.__version__ != "2.3.5":
        raise ValueError("use numpy 2.3.5")
    for mod in (database, greedy_mls):
        if root not in Path(mod.__file__).resolve().parents:
            raise ValueError("an installed package masks a pinned comparison module")


def kernel_tuner(tasks, observe, model, device, seed):
    """Run the upstream multi-start search and CostFunc on a finite CUDA domain."""
    import numpy as np
    from kernel_tuner.searchspace import Searchspace
    from kernel_tuner.strategies import greedy_mls
    from kernel_tuner.util import TuningBudget

    class Options(dict):
        __getattr__ = dict.__getitem__

    class Runner:
        def __init__(self, task):
            self.task = task
            self.evaluations = {}
            self.requests = []

        def add_strategy_time(self, seconds):
            # Host strategy time never enters the worker-seconds budget.
            if seconds < 0:
                raise ValueError("negative elapsed time")

        def run(self, configs, options):
            result = []
            for config in configs:
                code = Schedule(*map(int, config)).code
                self.requests.append(code)
                if len(self.requests) > 10000:
                    raise ValueError("non-progressing local search")
                if code not in self.evaluations:
                    options.budget.raise_exception_if_done()
                    ratio = observe(self.task, code)
                    self.evaluations[code] = dict(speed=ratio)
                    options.budget.add_evaluations()
                result.append(self.evaluations[code])
            return result

    orders, details = {}, {}
    for idx, task in enumerate(tasks):
        random.seed(seed + idx)
        np.random.seed(seed + idx)
        space = Searchspace(
            {"block_size_x": [64, 128, 256], "outputs": [1, 2, 4, 8], "stripe": [0, 1]},
            ["outputs != 1 or stripe == 0"],
            1024,
        )
        if {Schedule(*map(int, x)).code for x in space.list} != set(SCHEDULES):
            raise ValueError("strategy has a different domain")
        runner = Runner(task)
        opts = Options(
            strategy_options=dict(max_fevals=CAPS[-1]),
            budget=TuningBudget(max_fevals=CAPS[-1]),
            objective=["speed"],
            objective_higher_is_better=[True],
            verbose=False,
        )
        greedy_mls.tune(space, runner, opts)
        orders[task.id] = list(runner.evaluations)
        details[task.id] = runner.requests
    return dict(orders=orders, requests=[], decisions=details)


def population_search(tasks, observe, model, device, seed):
    """Sample actual OpenEvolve parents in each shape, with common Qwen leads."""
    from openevolve.database import DatabaseConfig, Program, ProgramDatabase

    def population(i):
        return ProgramDatabase(
            DatabaseConfig(
                in_memory=True,
                population_size=32,
                archive_size=12,
                feature_dimensions=["threads", "layout"],
                feature_bins={"threads": 3, "layout": 2},
                num_islands=2,
                random_seed=seed + i,
            )
        )

    dbs = {t.id: population(i) for i, t in enumerate(tasks)}
    random.seed(seed)
    orders = {t.id: [] for t in tasks}
    meta = {t.id: [] for t in tasks}
    calls = []
    for cap in CAPS:
        # Parent sampling and ranking use only the programs already evaluated.
        pool = {}
        for db in dbs.values():
            if db.programs:
                parent, others = db.sample(num_inspirations=2)
                for p in [parent, *others, db.get_best_program()]:
                    pool.setdefault(p.id, []).append(p.metrics["combined_score"])
        feedback = sorted(
            [(k, statistics.median(values)) for k, values in pool.items()],
            key=lambda pair: -pair[1],
        )[:4]
        left = [key for key in SCHEDULES if any(key not in uses for uses in orders.values())]
        query = request(device, tasks[0].op, "evolution", feedback, left if pool else [])
        lead, record = model.ask(query)
        calls.append(
            dict(
                key=record["key"],
                lead=lead,
                tokens=record["usage"]["total"],
                elapsed_s=record["elapsed_s"],
                checkpoint=cap,
            )
        )
        for t in tasks:
            db = dbs[t.id]
            line = orders[t.id]
            for step in range(len(line), cap):
                island = step % 2
                if not step:
                    parent, inspiration = None, []
                elif step == 1:
                    parent, inspiration = db.sample_from_island(0, num_inspirations=1)
                else:
                    parent, inspiration = db.sample_from_island(island, num_inspirations=2)
                if step in (0, *CAPS[:-1]) and lead not in line:
                    code = lead
                    reason = "model"
                else:

                    def differences(a, b):
                        u, v = SCHEDULES[a], SCHEDULES[b]
                        return (
                            (u.block != v.block) + (u.width != v.width) + (u.striped != v.striped)
                        )

                    def mutation(key):
                        # Prefer one edit from the sampled parent. Recombine
                        # toward the lead and the sampled inspirations.
                        rest = [differences(key, p.id) for p in inspiration]
                        return (
                            -differences(key, parent.id)
                            - 0.23 * differences(key, lead)
                            - 0.12 * (statistics.fmean(rest) if rest else 0)
                            + random.random() * 0.45
                        )

                    code = max((a for a in SCHEDULES if a not in line), key=mutation)
                    reason = "population"
                value = observe(t, code)
                pid = parent.id if parent else None
                program = Program(
                    id=code,
                    code=code,
                    language="schedule",
                    parent_id=pid,
                    timestamp=float(step),
                    generation=parent.generation + 1 if parent else 0,
                    metrics=dict(
                        combined_score=value,
                        threads=SCHEDULES[code].block,
                        layout=SCHEDULES[code].striped,
                    ),
                )
                if db.add(program, iteration=step, target_island=island) != code:
                    raise ValueError("unexpected archive rejection")
                db.increment_island_generation(island)
                db.next_island()
                line.append(code)
                meta[t.id].append(
                    dict(
                        code=code,
                        reason=reason,
                        parent=pid,
                        inspiration=[p.id for p in inspiration],
                        island=island,
                        lead=lead,
                    )
                )
    return dict(orders=orders, requests=calls, decisions=meta)


METHODS = {"kt_mls": kernel_tuner, "oe_database": population_search}
