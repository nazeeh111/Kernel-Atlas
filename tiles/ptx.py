"""Bounded, lane-local PTX 7.0 reader for the two post-study register tiles.

Registers store bits, including both halves of paired 32-bit moves. This is
a functional interpreter and logical traffic counter, never a clock model.
"""

from __future__ import annotations

import math
import re
import struct

from scripts.ptx import ARGUMENTS, div, entries, fixture, s32


def u32(v):
    return v & 0xFFFFFFFF


def u64(v):
    return v & 0xFFFFFFFFFFFFFFFF


def s64(v):
    return u64(v + (1 << 63)) - (1 << 63)


F = struct.Struct("<f")
U = struct.Struct("<I")


def bits(x):
    return U.unpack(F.pack(x))[0]


def real(x):
    return F.unpack(U.pack(u32(x)))[0]


OPS = {
    "mov.u32": u32,
    "mov.b32": u32,
    "mov.b64": u64,
    "cvta.to.global.u64": u64,
    "cvt.s64.s32": lambda x: u64(s32(x)),
    "cvt.u32.u64": u32,
    "cvt.u64.u32": u32,
    "not.pred": lambda x: not x,
    "or.pred": lambda a, b: bool(a or b),
    "or.b32": lambda a, b: u32(a | b),
    "or.b64": lambda a, b: u64(a | b),
    "and.b32": lambda a, b: u32(a & b),
    "shr.s32": lambda x, n: u32(s32(x) >> min(32, u32(n))),
    "shr.u32": lambda x, n: u32(x) >> min(32, u32(n)),
    "shr.u64": lambda x, n: u64(x) >> min(64, u32(n)),
    "shl.b32": lambda x, n: u32(x << min(32, u32(n))),
    "shl.b64": lambda x, n: u64(x << min(64, u32(n))),
    "mul.lo.s32": lambda x, y: u32(x * y),
    "mul.lo.s64": lambda x, y: u64(x * y),
    "mul.wide.s32": lambda x, y: u64(s32(x) * s32(y)),
    "mul.wide.u32": lambda x, y: u32(x) * u32(y),
    "min.s32": lambda x, y: u32(min(s32(x), s32(y))),
    "add.s32": lambda x, y: u32(x + y),
    "add.s64": lambda x, y: u64(x + y),
    "sub.s32": lambda x, y: u32(x - y),
    "div.s32": lambda x, y: u32(div(s32(x), s32(y))),
    "rem.s32": lambda x, y: u32(s32(x) - div(s32(x), s32(y)) * s32(y)),
    "setp.eq.b32": lambda x, y: u32(x) == u32(y),
    "setp.ge.s32": lambda x, y: s32(x) >= s32(y),
    "setp.gt.s32": lambda x, y: s32(x) > s32(y),
    "setp.lt.s32": lambda x, y: s32(x) < s32(y),
    "setp.ge.s64": lambda x, y: s64(x) >= s64(y),
    "setp.lt.s64": lambda x, y: s64(x) < s64(y),
    "setp.ge.u64": lambda x, y: u64(x) >= u64(y),
    "setp.lt.u64": lambda x, y: u64(x) < u64(y),
    "mul.rn.f32": lambda x, y: bits(real(x) * real(y)),
    "add.rn.f32": lambda x, y: bits(real(x) + real(y)),
    "sub.rn.f32": lambda x, y: bits(real(x) - real(y)),
}
PAIR = re.compile(r"mov\.b64\s+\{(%r\d+|tmp),\s*(%r\d+|tmp)\},\s*(%rd\d+);")
JOIN = re.compile(r"mov\.b64\s+(%rd\d+),\s*\{(%r\d+),\s*(%r\d+)\};")
MEM = re.compile(r"\[(%rd\d+)([+-]\d+)?\]")


def decode(ptx, name):
    [(actual, body)] = entries(ptx)
    if actual != name or ".version 7.0" not in ptx:
        raise ValueError("wrong entry point or version")
    ops = []
    ids = {"%ctaid.x": 0, "%tid.x": 1, "tmp": 2}
    init = [None] * 3
    labels = {}

    def reg(token, write=False):
        if write and not re.fullmatch(r"%(?:rd|r|p)\d+|tmp", token):
            raise ValueError("wrong destination")
        if token not in ids:
            if re.fullmatch(r"%(?:rd|r|p)\d+", token):
                val = None
            elif re.fullmatch(r"0f[0-9a-fA-F]{8}", token):
                val = int(token.removeprefix("0f"), 16)
            elif re.fullmatch(r"-?\d+", token):
                val = int(token)
            else:
                raise ValueError("unrecognized operand " + token)
            ids[token] = len(init)
            init.append(val)
        return ids[token]

    for line in body.splitlines():
        s = line.split("//")[0].strip()
        if not s or s.startswith(".reg ") or s == "}" or s == '.pragma "nounroll";':
            continue
        if s.endswith(":"):
            if s[:-1] in labels:
                raise ValueError("duplicate label")
            labels[s[:-1]] = len(ops)
            continue
        if s.startswith("{ .reg .b32 tmp; ") and s.endswith(" }"):
            s = s[len("{ .reg .b32 tmp; ") : -2]
        if match := PAIR.fullmatch(s):
            ops.append(
                ("split", reg(match[1], True), reg(match[2], True), reg(match[3]))
            )
        elif match := JOIN.fullmatch(s):
            ops.append(("join", reg(match[1], True), reg(match[2]), reg(match[3])))
        elif s == "ret;":
            ops.append(("ret",))
        elif match := re.fullmatch(r"(?:@(!?)(%p\d+)\s+)?bra(?:\.uni)?\s+(\$\w+);", s):
            ops.append(
                ("jump", match[3], reg(match[2]) if match[2] else None, match[1] == "!")
            )
        else:
            if not s.endswith(";"):
                raise ValueError("unsupported PTX: " + s)
            op, fields = s[:-1].split(None, 1)
            args = [f.strip() for f in fields.split(",")]
            if op in ("ld.param.b32", "ld.param.b64"):
                param = re.fullmatch(
                    r"\[" + re.escape(name) + r"_param_([0-6])\]", args[1]
                )
                if (
                    not param
                    or len(args) != 2
                    or ((op == "ld.param.b64") != (int(param[1]) <= 2))
                ):
                    raise ValueError("wrong arguments")
                ops.append(("param", reg(args[0], True), int(param[1])))
            elif op in ("ld.global.b32", "st.global.b32"):
                load = op.startswith("ld")
                value, addr = args if load else args[::-1]
                mem = MEM.fullmatch(addr)
                if not mem:
                    raise ValueError("invalid memory address")
                ops.append(
                    (
                        "load" if load else "store",
                        reg(value, load),
                        reg(mem[1]),
                        int(mem[2] or 0),
                    )
                )
            elif op in OPS and len(args) in (2, 3):
                ops.append(
                    (
                        len(args) - 1,
                        OPS[op],
                        reg(args[0], True),
                        *[reg(v) for v in args[1:]],
                    )
                )
            else:
                raise ValueError("unsupported instruction " + op)
    for i, ins in enumerate(ops):
        if ins[0] == "jump":
            ops[i] = ("jump", labels[ins[1]], *ins[2:])
    return init, ops


def run(program, task, block, groups, seed, extreme):
    init, ops = program
    src, oracle = fixture(task, seed, extreme)
    src = {a: bits(v) for a, v in src.items()}
    args = (*ARGUMENTS, task.rows, task.cols, task.inner, task.stride)
    seen = set()
    sectors = set()
    reads = stores = issued = 0
    error = 0.0
    for g in range(groups):
        for lane in range(block):
            r = init.copy()
            r[:2] = g, lane
            pc = 0
            visits = {}
            for _ in range(400000):
                ins = ops[pc]
                op = ins[0]
                pc += 1
                issued += 1
                if op == 1:
                    r[ins[2]] = ins[1](r[ins[3]])
                elif op == 2:
                    r[ins[2]] = ins[1](r[ins[3]], r[ins[4]])
                elif op == "param":
                    r[ins[1]] = args[ins[2]]
                elif op == "split":
                    x = r[ins[3]]
                    r[ins[1]], r[ins[2]] = u32(x), u32(x >> 32)
                elif op == "join":
                    r[ins[1]] = u32(r[ins[2]]) | (u32(r[ins[3]]) << 32)
                elif op == "jump":
                    if ins[2] is not None and r[ins[2]] is None:
                        raise ValueError("uninitialized predicate")
                    if ins[2] is None or bool(r[ins[2]]) != ins[3]:
                        pc = ins[1]
                elif op in ("load", "store"):
                    addr = r[ins[2]] + ins[3]
                    if addr % 4:
                        raise ValueError("unaligned access")
                    visit = visits.get(pc, 0)
                    visits[pc] = visit + 1
                    sectors.add((g, lane // 32, pc, visit, addr // 32))
                    if op == "load":
                        if addr not in src:
                            raise ValueError("padding or out-of-range load")
                        r[ins[1]] = src[addr]
                        reads += 1
                    else:
                        j = (addr - ARGUMENTS[2]) // 4
                        if j in seen or not 0 <= j < len(oracle):
                            raise ValueError("multiple owners or out-of-range write")
                        seen.add(j)
                        stores += 1
                        target, bound = oracle[j]
                        ratio = abs(real(r[ins[1]]) - target) / bound
                        if not math.isfinite(ratio) or ratio > 1:
                            raise ValueError("numerical error")
                        error = max(error, ratio)
                elif op == "ret":
                    break
                else:
                    raise ValueError("unknown operation")
            else:
                raise ValueError("instruction limit")
    if len(seen) != task.rows * task.cols:
        raise ValueError("incomplete grid")
    return {
        "task": task.id,
        "seed": seed,
        "extremes": extreme,
        "blocks": groups,
        "threads": groups * block,
        "word_loads": reads,
        "word_stores": stores,
        "thread_instructions": issued,
        "sectors_32b": len(sectors),
        "max_error_fraction": error,
    }
