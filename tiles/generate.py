"""Generate new CUDA, taking only blocking geometry from a source-only choice."""

from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from atlas.core import ROOT, atomic, digest, file_hash, read, save
from portability.archive import PANEL, SOURCE, get

HERE = ROOT / "tiles"
OPS = ("gemm", "distance")


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    lanes_m: int
    lanes_n: int

    def __post_init__(self):
        if (
            any(type(v) is not int for v in asdict(self).values())
            or self.k != 32
            or any(v not in (16, 32, 64) for v in (self.m, self.n))
            or any(v not in (8, 16, 32) for v in (self.lanes_m, self.lanes_n))
            or self.m % self.lanes_m
            or self.n % self.lanes_n
            or self.block > 256
            or self.width > 32
        ):
            raise ValueError("unsupported tile")

    @property
    def block(self):
        return self.lanes_m * self.lanes_n

    @property
    def width(self):
        return self.m * self.n // self.block

    def blocks(self, t):
        if t.op not in OPS:
            raise ValueError("matrix workloads only")
        return math.ceil(t.rows / self.m) * math.ceil(t.cols / self.n)

    def record(self):
        return dict(asdict(self), block=self.block, outputs_per_lane=self.width)


def select():
    panel = read(PANEL)
    data = get(SOURCE)
    lock = read(ROOT / "portability/freeze.json")
    if (
        lock["root"] != digest(lock["files"])
        or data["panel"] != digest(panel)
        or any(
            file_hash(p) != lock["files"][p.relative_to(ROOT).as_posix()]
            for p in [SOURCE, PANEL]
        )
    ):
        raise ValueError("source drift")
    ids = sorted(d["id"] for d in panel["devices"] if d["group"] == "source")
    if set(data["rows"]) != set(ids) or len(ids) != 52 or data["phase"] != "source":
        raise ValueError("source-only selection required")
    catalog = panel["catalogs"]["xgemm"]
    times = [data["rows"][i]["xgemm"] for i in ids]
    scores = [
        statistics.fmean(math.log(d) for d in values)
        for values in zip(*times, strict=True)
    ]
    best = min(range(len(scores)), key=scores.__getitem__)
    knobs = dict(
        zip(catalog["fields"], map(int, catalog["keys"][best].split(",")), strict=True)
    )
    t = Tile(*(knobs[k] for k in ("MWG", "NWG", "KWG", "MDIMC", "NDIMC")))
    return t, {
        "source_sha256": file_hash(SOURCE),
        "source_profiles": len(ids),
        "variants": len(scores),
        "criterion": "lowest equal-profile geometric mean archived duration",
        "index": best,
        "parameters": knobs,
        "tile": t.record(),
        "operating_point": "post-study functional transfer",
        "transferred_fields": ["MWG", "NWG", "KWG", "MDIMC", "NDIMC"],
        "hardware_action": "keep",
        "time_transfer": False,
    }


def emit(op, t):
    if op not in OPS or not isinstance(t, Tile):
        raise ValueError("unsupported specialization")
    args = {
        "MODE": OPS.index(op),
        "TILE_M": t.m,
        "TILE_N": t.n,
        "TILE_K": t.k,
        "LANES_M": t.lanes_m,
        "LANES_N": t.lanes_n,
    }
    return (
        "".join(f"#define {k} {v}\n" for k, v in args.items())
        + (HERE / "register.cuh").read_text()
    )


def write(out):
    t, record = select()
    hashes = {}
    for op in OPS:
        raw = emit(op, t)
        atomic(out / (op + ".cu"), raw)
        hashes[op] = sha256(raw.encode()).hexdigest()
    save(out / "transfer.json", dict(record, sources=hashes))
    return t, hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    print(write(a.out))
