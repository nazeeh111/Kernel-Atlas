"""Build a compact, redistributable panel from the upstream raw archives."""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.archive import (
    FAMILIES,
    HUB,
    PROFILES,
    check_blob,
    domain,
    extract,
    load_panel,
    store_panel,
)
from atlas.core import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "scratch/panels")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--target", action="store_true", help="extract only the sealed replay target")
    p.add_argument("--family", choices=FAMILIES)
    args = p.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    def get(fam, dev):
        file = args.raw / f"{fam}_{dev}.json.gz"
        if args.fetch and not file.exists():
            url = (
                f"https://raw.githubusercontent.com/AutoTuningAssociation/benchmark_hub/"
                f"{HUB['revision']}/cachefiles/{fam}_milo/{dev}.json.gz"
            )
            temp = file.with_suffix(".part")
            subprocess.run(["curl", "--retry", "3", "-fsSL", "-o", str(temp), url], check=True)
            check_blob(temp, HUB["blobs"][dev][fam])
            temp.replace(file)
        check_blob(file, HUB["blobs"][dev][fam])
        return file

    if args.target:
        from atlas.freeze import verify

        verify()
    devs = (
        [PROFILES["target_replay"]]
        if args.target
        else PROFILES["source"] + [PROFILES["validation"]]
    )
    for family in [args.family] if args.family else FAMILIES:
        # The source panel is the committed key list for the target pass.
        a100_file = args.out / f"{family}_A100.json.gz"
        keys = load_panel(a100_file)["keys"] if args.target else domain(get(family, "A100"), family)
        for dev in devs:
            path = args.out / f"{family}_{dev}.json.gz"
            panel = extract(get(family, dev), dev, family, keys)
            if dev != "A100":
                source = load_panel(a100_file)
                if any(panel[f] != source[f] for f in ("params", "shape", "keys")):
                    raise ValueError("incompatible upstream task or schedule")
            store_panel(path, panel)
            print(family, dev, dict(Counter(r["status"] for r in panel["rows"])), flush=True)


if __name__ == "__main__":
    main()
