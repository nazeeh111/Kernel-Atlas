"""Independent checkpoint builds for the final challenge. Includes all controls and continuations."""

from __future__ import annotations

from hashlib import sha256

from atlas.archive import load_panel, store_panel
from atlas.checks import equivalent, rebuild_jobs, verify_cases
from atlas.core import ROOT, atomic, digest, file_hash
from atlas.host import hidden
from atlas.ir import confirm, unit
from atlas.search import CAPS
from scripts.ptx import inspect


def cases(runs, cap):
    seed = 317501 + cap * 100
    pairs, common = rebuild_jobs(runs, cap)
    jobs = [(t, k, seed + 1000 + i, p, n) for i, (t, k, _, p, n) in enumerate(common)]
    return seed, pairs, jobs


def validate(runs, root, directory, work, llc):
    summary = []
    if not runs:
        raise ValueError("missing trials")
    for cap in CAPS:
        seed, pairs, jobs = cases(runs, cap)
        tag = digest([root, cap, seed, pairs, [(t.id, k, s) for t, k, s, _, _ in jobs]])
        record = directory / f"checkpoint-{cap}.json.gz"
        assembly = directory / f"checkpoint-{cap}.ptx"
        if not record.exists() and llc:
            output = work / f"checkpoint-{cap}"
            proof = confirm(pairs, seed, output, jobs, llc)
            ptx = (output / "kernels.ptx").read_text()
            proof["assembly"] = inspect(ptx, pairs, seed + 9000)
            atomic(assembly, ptx)
            store_panel(record, dict(request=tag, proof=proof, pairs=pairs, digest=digest(proof)))
        data = load_panel(record)
        proof = data["proof"]
        build = proof["build"]
        if not (
            data["request"] == tag
            and data["digest"] == digest(proof)
            and data["pairs"] == [list(pair) for pair in pairs]
            and proof["seed"] == seed
            and proof["backend"] == "host-adapted CUDA IR"
            and build["engine"] == "clang-cuda-device-ir"
            and build["kernels"] == len(pairs)
            and build["unit"] == sha256(unit(pairs).encode()).hexdigest()
            and build["sdk_shim"] == file_hash(ROOT / "kernels/frontend.h")
            and build["ptx"] == file_hash(assembly) == proof["assembly"]["sha256"]
        ):
            raise ValueError("checkpoint identity mismatch")
        equivalent(inspect(assembly.read_text(), pairs, seed + 9000), proof["assembly"])
        count = verify_cases(proof["cases"], [*hidden(pairs, seed), *jobs])
        summary.append(
            dict(
                checkpoint=cap,
                seed=seed,
                programs=len(pairs),
                full_size=len(jobs),
                cases=count,
                assembly_cases=4 * len(pairs),
                max_error_fraction=max(c["error_over_bound"] for c in proof["cases"]),
            )
        )
        print("validated", summary[-1], flush=True)
    return summary
