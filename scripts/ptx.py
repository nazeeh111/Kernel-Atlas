"""Bounded interpreter for the exact lane-local PTX subset emitted by this project.

This is a functional check. It does not model instruction issue, clocks, or caches.
A warp sector count is a grouping of lane addresses at an instruction occurrence.
No external code is evaluated and unknown instructions are rejected.
"""

from __future__ import annotations

import argparse
import gzip
import math
import random
import re
import struct
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.archive import store_panel
from atlas.core import OPS, ROOT, SCHEDULES, Task, atomic, save
from atlas.ir import identifier, unit

F32 = struct.Struct("<f")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def s32(x):
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def div(a, b):
    return (1 if (a < 0) == (b < 0) else -1) * (abs(a) // abs(b))


def fdiv(x, y):
    return f32(x / y)


def fuse(a, b, c):
    return s32(a * b + c)


# The only transcendental is a finite non-positive input to libdevice expf.
# Its CPU substitute is rounded to FP32. This does not emulate libdevice bitwise.
OPS2 = {
    "mul.lo.s32": lambda x, y: s32(x * y),
    "mul.lo.s64": lambda x, y: (x * y) & ((1 << 64) - 1),
    "mul.wide.u32": lambda x, y: (x & 0xFFFFFFFF) * (y & 0xFFFFFFFF),
    "mul.wide.s32": lambda x, y: s32(x) * s32(y),
    "add.s64": lambda x, y: (x + y) & ((1 << 64) - 1),
    "add.s32": lambda x, y: s32(x + y),
    "sub.s32": lambda x, y: s32(x - y),
    "or.b32": lambda x, y: s32(x | y),
    "shl.b32": lambda x, y: s32(x << y),
    "shl.b64": lambda x, y: (x << y) & ((1 << 64) - 1),
    "div.s32": div,
    "rem.s32": lambda x, y: x - div(x, y) * y,
    "setp.eq.b32": lambda x, y: x == y,
    "setp.ne.b64": lambda x, y: x != y,
    "setp.ge.s32": lambda x, y: s32(x) >= s32(y),
    "setp.lt.s32": lambda x, y: s32(x) < s32(y),
    "setp.ge.f32": lambda x, y: x >= y,
    "add.rn.f32": lambda x, y: f32(x + y),
    "sub.rn.f32": lambda x, y: f32(x - y),
    "mul.rn.f32": lambda x, y: f32(x * y),
    "div.rn.f32": fdiv,
    "max.f32": max,
}
OPS1 = {
    "mov.u32": int,
    "mov.b32": lambda x: x,
    "cvt.u64.u32": lambda x: x & 0xFFFFFFFF,
    "cvt.s64.s32": s32,
    "cvta.to.global.u64": int,
    "not.pred": lambda x: not x,
    "abs.f32": abs,
    "neg.f32": lambda x: -x,
}
ARGUMENTS = (1 << 40, 2 << 40, 3 << 40)
MEM = re.compile(r"\[(%rd\d+)([+-]\d+)?\]")


def entries(text):
    matches = list(re.finditer(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\(", text))
    if not matches or ".target sm_80" not in text or ".address_size 64" not in text:
        raise ValueError("unexpected PTX module")
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield m[1], text[m.end() : end].split("{", 1)[1]


def decode(name, body):
    registers = {"%ctaid.x": 0, "%tid.x": 1, "param0": 2, "retval0": 3}
    init = [None] * 4
    labels = {}
    code = []

    def slot(s, write=False):
        if s in registers:
            if write and not s.startswith("%"):
                raise ValueError("invalid register destination")
            return registers[s]
        if re.fullmatch(r"%[a-z]+\d+", s):
            value = None
        elif write:
            raise ValueError("invalid register destination")
        elif re.fullmatch("-?[0-9]+", s):
            value = int(s)
        elif re.fullmatch("0f[0-9a-fA-F]{8}", s):
            value = struct.unpack(">f", bytes.fromhex(s[2:]))[0]
        else:
            raise ValueError("unknown operand " + s)
        registers[s] = len(init)
        init.append(value)
        return len(init) - 1

    for raw in body.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith((".reg ", ".param ", "{", "}")):
            continue
        if line.endswith(":"):
            if line[:-1] in labels:
                raise ValueError("duplicate label")
            labels[line[:-1]] = len(code)
            continue
        if not line.endswith(";"):
            raise ValueError("unrecognized statement: " + line)
        parts = line[:-1].split(None, 1)
        op = parts[0]
        if op == "ret":
            code.append(("ret",))
            continue
        if op.startswith("@"):
            pred = op[1:].lstrip("!")
            branch, where = parts[1].split()
            if branch != "bra" or not pred.startswith("%p"):
                raise ValueError("unsupported predication")
            code.append(("if", where, slot(pred), "!" in op))
            continue
        fields = [s.strip() for s in parts[1].split(",")]
        if op.startswith("ld.param."):
            src = fields[1].strip("[]")
            if src == "retval0":
                code.append(("copy", slot(fields[0], True), 3))
            else:
                arg = re.fullmatch(re.escape(name) + r"_param_([0-6])", src)
                if not arg:
                    raise ValueError("unknown parameter")
                code.append(("param", slot(fields[0], True), int(arg[1])))
        elif op == "st.param.b32" and fields[0] == "[param0]":
            code.append(("copy", 2, slot(fields[1])))
        elif op == "call.uni" and fields == ["(retval0)", "__nv_expf", "(param0)"]:
            code.append(("exp",))
        elif op in ("bra", "bra.uni"):
            code.append(("goto", fields[0]))
        elif op in ("st.global.b32", "ld.global.b32"):
            load = op.startswith("ld.")
            reg, addr = fields if load else fields[::-1]
            match = MEM.fullmatch(addr)
            if not match:
                raise ValueError("unsupported memory operand")
            code.append(
                ("load" if load else "store", slot(reg, load), slot(match[1]), int(match[2] or 0))
            )
        elif op in OPS1 or op in OPS2 or op in ("selp.f32", "mad.lo.s32"):
            fn = (
                OPS1.get(op)
                or OPS2.get(op)
                or (fuse if op == "mad.lo.s32" else lambda x, y, c: x if c else y)
            )
            n = 1 if op in OPS1 else 2 if op in OPS2 else 3
            if len(fields) != n + 1:
                raise ValueError("wrong operand count")
            code.append((n, slot(fields[0], True), fn, *map(slot, fields[1:])))
        else:
            raise ValueError("unsupported instruction " + op)
    for pc, ins in enumerate(code):
        if ins[0] in ("if", "goto"):
            code[pc] = (ins[0], labels[ins[1]], *ins[2:])
    return init, code


def fixture(t, seed, extremes):
    rand = random.Random(seed)
    m, n, k = t.rows, t.cols, t.inner

    def samples(count):
        if extremes:
            return [
                rand.choice([0.0, -1000.0, 1000.0, -64.0, 64.0, 2.0**-21, -0.25])
                for _ in range(count)
            ]
        return [f32(rand.uniform(-4, 4)) for _ in range(count)]

    x = samples(m * k if t.op in OPS[:2] else m * n)
    y = samples(
        k * n
        if t.op in OPS[:2]
        else n
        if t.op == "bias_relu"
        else 1
        if t.op == "transpose"
        else m * n
    )
    values = []
    for idx in range(m * n):
        i, j = divmod(idx, n)
        scale = 0.0
        if t.op in OPS[:2]:
            a = x[i * k : i * k + k]
            b = y[j::n]
            if t.op == "gemm":
                products = [u * v for u, v in zip(a, b, strict=True)]
                z = math.fsum(products)
                scale = math.fsum(map(abs, products)) * (k + 1) * 2**-23
            else:
                z = math.fsum((u - v) ** 2 for u, v in zip(a, b, strict=True))
        elif t.op == "transpose":
            z = x[j * m + i]
        elif t.op == "bias_relu":
            z = max(0.0, x[idx] + y[j])
        elif t.op == "silu_gate":
            a = x[idx]
            z = 0.0 if a < -700 else a * y[idx] / (1 + math.exp(-a))
        else:
            z = 0.625 * x[idx] + 0.375 * y[idx]
        values.append((z, 2.0e-5 + 3.0e-5 * abs(z) + scale))
    inputs = {
        base + 4 * t.stride * i: v
        for base, items in zip(ARGUMENTS[:2], (x, y))
        for i, v in enumerate(items)
    }
    return inputs, values


def execute(decoded, t, schedule, seed, extremes=False):
    init, code = decoded
    source, expect = fixture(t, seed, extremes)
    args = (*ARGUMENTS, t.rows, t.cols, t.inner, t.stride)
    count = t.rows * t.cols
    writes = {}
    sectors = set()
    transactions = Counter()
    maximum = 0.0
    issued = 0
    blocks = math.ceil(count / (schedule.block * schedule.width))
    for group in range(blocks):
        for lane in range(schedule.block):
            r = init.copy()
            r[0], r[1] = group, lane
            pc = 0
            visits = {}
            for step in range(10000):
                ins = code[pc]
                kind = ins[0]
                pc += 1
                if kind == 1:
                    r[ins[1]] = ins[2](r[ins[3]])
                elif kind == 2:
                    r[ins[1]] = ins[2](r[ins[3]], r[ins[4]])
                elif kind == 3:
                    r[ins[1]] = ins[2](r[ins[3]], r[ins[4]], r[ins[5]])
                elif kind == "param":
                    r[ins[1]] = args[ins[2]]
                elif kind == "copy":
                    r[ins[1]] = r[ins[2]]
                elif kind == "exp":
                    r[3] = f32(math.exp(r[2]))
                elif kind == "goto":
                    pc = ins[1]
                elif kind == "if":
                    if r[ins[2]] is None:
                        raise ValueError("uninitialized predicate")
                    if bool(r[ins[2]]) != ins[3]:
                        pc = ins[1]
                elif kind in ("load", "store"):
                    address = r[ins[2]] + ins[3]
                    if address % 4:
                        raise ValueError("unaligned access")
                    visit = visits.get(pc, 0)
                    visits[pc] = visit + 1
                    sectors.add((group, lane // 32, pc, visit, address // 32))
                    transactions[kind] += 1
                    if kind == "load":
                        if address not in source:
                            raise ValueError("out-of-domain read")
                        r[ins[1]] = source[address]
                    else:
                        index = (address - ARGUMENTS[2]) // 4
                        if not 0 <= index < count or index in writes:
                            raise ValueError("out-of-domain or duplicate write")
                        z = writes[index] = r[ins[1]]
                        reference, bound = expect[index]
                        err = abs(z - reference) / bound
                        if not math.isfinite(err) or err > 1:
                            raise ValueError(f"numeric failure at {index} in {t.id} ({err} bounds)")
                        maximum = max(maximum, err)
                elif kind == "ret":
                    issued += step + 1
                    break
                else:
                    raise ValueError("unknown instruction")
            else:
                raise ValueError("instruction limit reached")
    if len(writes) != count:
        raise ValueError("incomplete output")
    return dict(
        task=t.id,
        seed=seed,
        extremes=extremes,
        blocks=blocks,
        threads=blocks * schedule.block,
        thread_instructions=issued,
        word_loads=transactions["load"],
        word_stores=len(writes),
        sectors_32b=len(sectors),
        max_error_fraction=maximum,
    )


def inspect(text, pairs, seed):
    expected = {identifier(o, s): (o, s) for o, s in pairs}
    results = {}
    for name, body in entries(text):
        op, key = expected.pop(name)
        spec = SCHEDULES[key]
        prog = decode(name, body)
        cases = []
        for i, (m, n, k, stride) in enumerate(
            [(3, 33, 7, 2), (2, 64, 4, 1), (1, spec.block * spec.width + 3, 3, 3), (3, 11, 1, 1)]
        ):
            task = Task(op, m, n, k if op in OPS[:2] else 1, stride)
            cases.append(execute(prog, task, spec, seed + i, i == 3))
        results[name] = dict(op=op, code=key, static_instructions=len(prog[1]), cases=cases)
    if expected:
        raise ValueError("missing entries")
    return dict(
        engine="bounded PTX functional interpreter",
        seed=seed,
        entries=results,
        sha256=sha256(text.encode()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ptx", type=Path)
    p.add_argument("--llc", type=Path)
    p.add_argument("--work", type=Path, default=ROOT / "scratch/ptx")
    p.add_argument("--out", type=Path, default=ROOT / "scratch/ptx-checked")
    p.add_argument("--seed", type=int, default=70931)
    args = p.parse_args()
    pairs = [(op, s) for op in OPS for s in SCHEDULES]
    if args.llc:
        args.work.mkdir(exist_ok=True, parents=True)
        (args.work / "full.cu").write_text(unit(pairs))
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-x",
                "cuda",
                "--cuda-device-only",
                "-nocudainc",
                "-nocudalib",
                "--cuda-gpu-arch=sm_80",
                "-include",
                str(ROOT / "kernels/frontend.h"),
                "-S",
                "-emit-llvm",
                "-O2",
                "-ffp-contract=off",
                "full.cu",
                "-o",
                "full.ll",
            ],
            cwd=args.work,
            check=True,
        )
        subprocess.run(
            [
                str(args.llc.resolve()),
                "-march=nvptx64",
                "-mcpu=sm_80",
                "-mattr=+ptx70",
                "-O2",
                "full.ll",
                "-o",
                "full.ptx",
            ],
            cwd=args.work,
            check=True,
        )
        path = args.work / "full.ptx"
    elif args.ptx:
        path = args.ptx
    else:
        path = ROOT / "traces/ptx/catalog.ptx.gz"
    text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    args.out.mkdir(exist_ok=True, parents=True)
    data = inspect(text, pairs, args.seed)
    atomic(args.out / "catalog.ptx.gz", gzip.compress(text.encode(), mtime=0))
    store_panel(args.out / "functional.json.gz", data)
    all_cases = [case for result in data["entries"].values() for case in result["cases"]]
    summary = dict(
        sha256=data["sha256"],
        unit_sha256=sha256(unit(pairs).encode()).hexdigest(),
        programs=len(pairs),
        tests=len(all_cases),
        max_error_fraction=max(r["max_error_fraction"] for r in all_cases),
        loads=sum(r["word_loads"] for r in all_cases),
        stores=sum(r["word_stores"] for r in all_cases),
        thread_instructions=sum(r["thread_instructions"] for r in all_cases),
    )
    save(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
