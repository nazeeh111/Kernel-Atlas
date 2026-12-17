"""Independent Clang device compilation for the finalists at each checkpoint."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.archive import load_panel, store_panel
from atlas.checks import rebuild_jobs as jobs
from atlas.core import ROOT, atomic, digest
from atlas.freeze import verify
from atlas.ir import confirm
from atlas.simulator import DESIGN
from scripts.ptx import inspect as inspect_ptx

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--llc", type=Path, help="LLVM llc executable with NVPTX support")
    p.add_argument("--caps", nargs="+", type=int, choices=DESIGN["checkpoints"])
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    phase = "development" if args.development else "test"
    root = ROOT / "traces" / phase
    freeze = None if args.development else verify()["root"]
    runs = [load_panel(root / (mode + ".json.gz")) for mode in DESIGN["comparators"]]
    for cap in args.caps or DESIGN["checkpoints"]:
        pairs, extras = jobs(runs, cap)
        seed = DESIGN["host_test_seed"] + cap * 100
        work = args.work / f"checkpoint-{cap}"
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"checkpoint-{cap}.json.gz"
        identity = digest(
            [freeze, phase, cap, pairs, [(t.id, key, s) for t, key, s, _, _ in extras]]
        )
        if path.exists():
            old = load_panel(path)
            if old["request"] != identity or old["digest"] != digest(old["proof"]):
                raise ValueError("changed rebuild checkpoint")
            if bool(args.llc) != bool(old["proof"]["build"].get("ptx")):
                raise ValueError("different compiler settings, choose a fresh output directory")
            print(cap, "previously recorded", flush=True)
            continue
        proof = confirm(pairs, seed, work, extras, args.llc)
        if args.llc:
            text = (work / "kernels.ptx").read_text()
            proof["assembly"] = inspect_ptx(text, pairs, seed + 9000)
            atomic(args.out / f"checkpoint-{cap}.ptx", text)
        store_panel(path, dict(request=identity, pairs=pairs, proof=proof, digest=digest(proof)))
        print(cap, len(pairs), "distinct programs", len(proof["cases"]), "host checks", flush=True)
