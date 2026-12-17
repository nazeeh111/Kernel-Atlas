"""A deliberately small kernel language. Proposals are data, never executable model text."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ("gemm", "distance", "axpby", "transpose", "bias_relu", "silu_gate")
CLASSES = ("compute", "memory", "fused")
KNOWN = OPS[::2]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return sha256(canonical(obj).encode()).hexdigest()


def file_hash(path):
    h = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data if isinstance(data, bytes) else data.encode())
        stream.flush()
        import os

        os.fsync(stream.fileno())
    temp.replace(path)


def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def geomean(values):
    vals = list(values)
    if not vals or any(not math.isfinite(x) or x <= 0 for x in vals):
        raise ValueError("positive, finite observations required")
    return math.exp(statistics.fmean(map(math.log, vals)))


@dataclass(frozen=True)
class Schedule:
    block: int
    width: int
    striped: int

    def __post_init__(self):
        for value, choices in zip(
            (self.block, self.width, self.striped), ((64, 128, 256), (1, 2, 4, 8), (0, 1))
        ):
            if type(value) is not int or value not in choices:
                raise ValueError("out-of-domain schedule")
        if self.width == 1 and self.striped:
            raise ValueError("duplicate scalar layout")

    @property
    def code(self):
        return f"b{self.block}w{self.width}{'s' if self.striped else 'p'}"


SPACE = tuple(
    Schedule(b, w, s) for b, w, s in product((64, 128, 256), (1, 2, 4, 8), (0, 1)) if w > 1 or not s
)
SCHEDULES = {s.code: s for s in SPACE}


@dataclass(frozen=True)
class Task:
    op: str
    rows: int
    cols: int
    inner: int = 1
    stride: int = 1

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError("unknown operator")
        if any(
            type(d) is not int or d < 1 or d > 65536
            for d in (self.rows, self.cols, self.inner, self.stride)
        ):
            raise ValueError("invalid shape")
        if self.stride not in (1, 2, 3) or self.inner > 2048:
            raise ValueError("unsupported layout or depth")
        if self.category != "compute" and self.inner != 1:
            raise ValueError("only matrix tasks take an inner dimension")
        if max(self.rows * self.cols, self.inner * max(self.rows, self.cols)) * self.stride > 2**26:
            raise ValueError("size limit")

    @property
    def id(self):
        return f"{self.op}-{self.rows}x{self.cols}x{self.inner}-s{self.stride}"

    @property
    def category(self):
        return CLASSES[OPS.index(self.op) // 2]

    @property
    def split(self):
        return "familiar" if self.op in KNOWN else "novel"

    def record(self):
        return dict(asdict(self), id=self.id, category=self.category, split=self.split)


def emit(op, code):
    """Produce a standalone CUDA translation unit using a reviewed template."""
    if op not in OPS or code not in SCHEDULES:
        raise ValueError("unknown operator or schedule")
    s = SCHEDULES[code]
    defines = f"#define OP {OPS.index(op)}\n#define BLOCK {s.block}\n#define WIDTH {s.width}\n#define STRIPED {s.striped}\n"
    return defines + (ROOT / "kernels" / "lane.cuh").read_text()
