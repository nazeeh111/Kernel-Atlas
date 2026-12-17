"""Optional single-device evaluator. No CUDA imports until an explicit optimize call.

An execution decision exists in the current Python process only. Neither a stored
trace, a simulated gain nor a digest is accepted as a hardware certificate.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .core import OPS, ROOT, SCHEDULES, Task, emit
from .host import hidden
from .metrics import compare
from .policy import Atlas, Device, Label, Prior, arms
from .simulator import DESIGN


@dataclass
class Result:
    implementation: object
    status: str
    trace: dict
    source: str | None = None


def vendor(task):
    import torch

    return {
        "gemm": lambda x, y: torch.mm(x, y),
        "distance": lambda x, y: torch.cdist(
            x, y.mT, compute_mode="donot_use_mm_for_euclid_dist"
        ).square(),
        "axpby": lambda x, y: torch.lerp(y, x, 0.625),
        "transpose": lambda x, y: x.mT.clone(memory_format=torch.contiguous_format),
        "bias_relu": lambda x, y: torch.relu(x + y),
        "silu_gate": lambda x, y: torch.nn.functional.silu(x) * y,
    }[task.op]


def shapes(task):
    m, n, k = task.rows, task.cols, task.inner
    if task.op in OPS[:2]:
        return (m, k), (k, n)
    if task.op == "transpose":
        return (n, m), (1,)
    return (m, n), (n,) if task.op == "bias_relu" else (m, n)


def valid_layout(tensor, shape, step):
    return (
        tuple(tensor.shape) == shape
        and tensor.stride(-1) == step
        and (len(shape) == 1 or tensor.stride(0) == shape[-1] * step)
    )


def inputs(task, seed, pattern):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    result = []
    for shape in shapes(task):
        n = math.prod(shape)
        store = torch.randn(n * task.stride, generator=gen, dtype=torch.float32)
        logical = store[:: task.stride]
        if pattern == 1:
            logical.zero_()
        if pattern == 2:
            logical.copy_(torch.where(torch.arange(n) % 2 == 0, 64.0, -64.0))
            logical[::5] *= 2**-30
        if pattern == 3:
            logical.fill_(1000.0)
            logical[::3] = -1000.0
            logical[::7] = 0.125
        if pattern == 4:
            logical *= torch.exp2(torch.randint(-18, 6, (n,), generator=gen).float())
        result.append(store.cuda()[:: task.stride].view(*shape))
    return result


def oracle(task, x, y):
    import torch

    a, b = x.cpu().double(), y.cpu().double()
    if task.op == "distance":
        # Chunk rows to avoid materializing m*n*k words at once.
        count = max(1, (1 << 20) // (task.inner * task.cols))
        z = torch.cat([(t.unsqueeze(2) - b.unsqueeze(0)).square().sum(1) for t in a.split(count)])
    elif task.op == "axpby":
        z = 0.625 * a + 0.375 * b
    elif task.op == "silu_gate":
        z = a * torch.sigmoid(a) * b
    else:
        z = vendor(task)(a, b)
    bound = 2e-5 + 3e-5 * z.abs()
    if task.op == "gemm":
        bound += (a.abs() @ b.abs()) * (task.inner + 1) * 2**-23
    return z, bound


def compile_kernel(op, code):
    import cupy as cp

    raw = cp.RawKernel(
        emit(op, code), "atlas_generated", options=("--std=c++17", "--fmad=false", "--ftz=false")
    )
    raw.compile()
    return raw


def launch(raw, code, task, x, y, guarded=False):
    import cupy as cp
    import numpy as np
    import torch

    s = SCHEDULES[code]
    count = task.rows * task.cols
    edge = 41 if guarded else 0
    storage = torch.empty(count + 2 * edge, device=x.device, dtype=torch.float32)
    if guarded:
        storage.fill_(float("nan"))
    out = storage[edge : edge + count].view(task.rows, task.cols)
    grid = (count + s.block * s.width - 1) // (s.block * s.width)
    with (
        cp.cuda.Device(x.device.index),
        cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream),
    ):
        buffers = tuple(cp.from_dlpack(a) for a in (x, y, out))
        if any(c.data.ptr != a.data_ptr() for c, a in zip(buffers, (x, y, out))):
            raise RuntimeError("a conversion copied a kernel buffer")
        raw(
            (grid,),
            (s.block,),
            buffers + tuple(map(np.int32, (task.rows, task.cols, task.inner, task.stride))),
        )
    if guarded:
        torch.cuda.synchronize()
        if not (torch.isnan(storage[:edge]).all() and torch.isnan(storage[-edge:]).all()):
            raise ValueError("modified guards")
    return out


def check(task, fn, x, y, ref):
    import torch

    before = (x.clone(), y.clone())
    actual = fn(x, y)
    torch.cuda.synchronize()
    z, bound = ref
    if (
        not isinstance(actual, torch.Tensor)
        or actual.device != x.device
        or actual.dtype != torch.float32
        or actual.shape != z.shape
        or not actual.is_contiguous()
        or not torch.equal(before[0], x)
        or not torch.equal(before[1], y)
    ):
        raise ValueError("shape, precision, layout or mutation")
    ratio = (actual.detach().cpu().double() - z).abs() / bound
    if not torch.isfinite(ratio).all() or ratio.max().item() > 1:
        raise ValueError("output disagrees with FP64 reference")
    return ratio.max().item()


def timed(functions, x, y, count, seed):
    import torch

    order = list(functions)
    rng = random.Random(seed)
    values = {k: [] for k in order}
    for _ in range(6):
        for fn in functions.values():
            fn(x, y)
    torch.cuda.synchronize()
    for _ in range(count):
        rng.shuffle(order)
        for k in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = functions[k](x, y)
            end.record()
            end.synchronize()
            dt = 1000 * start.elapsed_time(end)
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("bad CUDA timing")
            values[k].append(dt)
            del out
    return values


def dispatch(fn, x, y):
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = fn(x, y)
        torch.cuda.synchronize()
        del out
    kernels = [e.name for e in prof.events() if str(e.device_type).split(".")[-1] == "CUDA"]
    if len(kernels) != 1 or not re.fullmatch(r"(?:void )?atlas_generated(?:\(.*\))?", kernels[0]):
        raise ValueError("unexpected device dispatch")
    return kernels


def child(task, code, seed, device, confirm):
    import cupy as cp
    import torch

    torch.cuda.set_device(device)
    cp.cuda.Device(device).use()
    raw = compile_kernel(task.op, code)
    cases = []
    for t, _, s, pattern, _ in [*hidden([(task.op, code)], seed), (task, code, seed, 0, 0)]:
        x, y = inputs(t, s, pattern)
        err = check(t, lambda a, b: launch(raw, code, t, a, b, True), x, y, oracle(t, x, y))
        cases.append(dict(task=t.id, seed=s, pattern=pattern, error_over_bound=err))
    data = dict(
        cases=cases,
        source=sha256(emit(task.op, code).encode()).hexdigest(),
        device=torch.cuda.get_device_name(device),
        seed=seed,
    )
    if confirm:
        old = vendor(task)
        functions = dict(
            vendor=old,
            compiled=torch.compile(old, fullgraph=True, dynamic=False),
            generated=lambda a, b: launch(raw, code, task, a, b),
        )
        ref = oracle(task, x, y)
        for fn in functions.values():
            check(task, fn, x, y, ref)
        data["dispatch"] = dispatch(functions["generated"], x, y)
        data["timing_us"] = timed(functions, x, y, 41, seed)
    print("ATLAS_RESULT " + json.dumps(data, allow_nan=False))


def fresh(task, code, seed, device, tool, scratch):
    with tempfile.TemporaryDirectory(dir=scratch, ignore_cleanup_errors=True) as tmp:
        env = dict(
            os.environ,
            CUPY_CACHE_DIR=tmp,
            TORCHINDUCTOR_CACHE_DIR=tmp,
            TRITON_CACHE_DIR=tmp,
            CUDA_CACHE_DISABLE="1",
        )
        cmd = [
            sys.executable,
            "-m",
            "atlas.cuda",
            json.dumps(asdict(task)),
            code,
            str(seed),
            str(device),
            "1" if tool is None else "0",
        ]
        if tool:
            cmd = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "93", *cmd]
        run = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=900)
        if run.returncode:
            raise RuntimeError("GPU check worker failed")
        lines = [line[13:] for line in run.stdout.splitlines() if line.startswith("ATLAS_RESULT ")]
        if len(lines) != 1:
            raise ValueError("missing worker result")
        data = json.loads(lines[0])
        if (
            data["source"] != sha256(emit(task.op, code).encode()).hexdigest()
            or data["seed"] != seed
        ):
            raise ValueError("worker identity changed")
        if tool:
            summary = [
                line
                for line in (run.stderr + "\n" + run.stdout).splitlines()
                if "SUMMARY:" in line and "=========" in line
            ]
            if len(summary) != 1 or not re.search(
                r"(?:ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards)", summary[0]
            ):
                raise ValueError("missing clean sanitizer evidence")
            data.update(tool=tool, summary=summary[0].strip())
        return data


def optimize(task, existing, *, sources=None, cap=8, scratch=ROOT / "scratch"):
    """Optimize an FP32 inference callable. Any missing gate returns existing unchanged.

    existing(x,y) must implement the documented operator without modifying its inputs.
    sources optionally maps Device to lists of Label from earlier measurements.
    The default simulated source can rank proposals but never satisfy a check.
    An explicit empty mapping requests a cold start.
    """
    start = time.monotonic()
    log = dict(task=task.record(), backend="cuda", attempts=[], probes=[], tokens=0)

    def keep(why):
        log.update(reason=why, wall_s=time.monotonic() - start)
        return Result(existing, "keep", log)

    if type(cap) is not int or not 1 <= cap <= len(SCHEDULES):
        raise ValueError("invalid search capacity")
    if not shutil.which("compute-sanitizer"):
        return keep("missing compute-sanitizer")
    try:
        import cupy as cp
        import torch

        from .search import probe_plan

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return keep("CUDA required")
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
        ):
            return keep("full FP32 required")
        device = torch.cuda.current_device()
        if torch.cuda.get_device_capability(device)[0] == 9:
            from .freeze import verify

            verify()
        cp.cuda.Device(device).use()
        props = cp.cuda.runtime.getDeviceProperties(device)
        # Runtime clocks give nominal descriptors only. Do not infer timings from them.
        bw = props["memoryClockRate"] * 2 * props["memoryBusWidth"] / 8e6
        rate = props["multiProcessorCount"] * props["clockRate"] * 128 * 2 / 1e9
        target = Device(torch.cuda.get_device_name(device), "NVIDIA", bw, rate, props["warpSize"])
        log.update(device=asdict(target), torch=str(torch.__version__), cupy=cp.__version__)
        Path(scratch).mkdir(exist_ok=True, parents=True)
        if sources is None:
            from .archive import load_panel
            from .experiment import SOURCE
            from .simulator import source_labels

            sources = source_labels(load_panel(SOURCE))
            log["prior"] = "simulated archive"
        else:
            log["prior"] = "caller" if sources else "empty"
        prior = Prior(sources, target)
        probes = []
        # Build anchor cases from shapes different from the user's task.
        for i, (t, a) in enumerate(probe_plan(prior, "atlas")):
            if t.id == task.id:
                continue
            started = time.monotonic()
            event = dict(task=t.id, code=a.code)
            log["probes"].append(event)
            try:
                x, y = inputs(t, 2300 + i, 0)
                raw = compile_kernel(t.op, a.code)

                def fn(x, y, _raw=raw, _a=a, _t=t):
                    return launch(_raw, _a.code, _t, x, y)

                old = vendor(t)
                expected = oracle(t, x, y)
                check(t, old, x, y, expected)
                check(t, fn, x, y, expected)
                compiled = torch.compile(old, fullgraph=True, dynamic=False)
                check(t, compiled, x, y, expected)
                event["timing_us"] = samples = timed(
                    dict(vendor=old, compiled=compiled, generated=fn), x, y, 7, i
                )
                ratio = min(st.median(samples[k]) for k in ("vendor", "compiled")) / st.median(
                    samples["generated"]
                )
                probes.append(Label(a, math.log(ratio)))
            finally:
                event["wall_s"] = time.monotonic() - started
        policy = Atlas(prior, probes)
        x, y = inputs(task, 3019, 0)
        old = vendor(task)
        functions = dict(
            existing=existing,
            vendor=old,
            compiled=torch.compile(old, fullgraph=True, dynamic=False),
        )
        ref = oracle(task, x, y)
        for fn in functions.values():
            check(task, fn, x, y, ref)
        history = []
        variants = arms(task)
        for step in range(cap):
            choice = policy.decide(variants, history)
            if not choice.arm:
                log["stop"] = choice.reason
                break
            a = choice.arm
            event = dict(code=a.code, action=choice.action)
            log["attempts"].append(event)
            started = time.monotonic()
            try:
                raw = compile_kernel(task.op, a.code)

                def fn(x, y, _raw=raw, _a=a):
                    return launch(_raw, _a.code, task, x, y)

                check(task, lambda x, y: launch(raw, a.code, task, x, y, True), x, y, ref)
                event["timing_us"] = times = timed(
                    dict(functions, generated=fn), x, y, 7, 100 + step
                )
                ratio = min(st.median(times[k]) for k in functions) / st.median(times["generated"])
                history.append(Label(a, math.log(ratio)))
            finally:
                event["wall_s"] = time.monotonic() - started
        best = max(history, key=lambda h: h.log_gain, default=None)
        if not best or best.log_gain < math.log(DESIGN["minimum_ratio"]):
            return keep("no promising proposal")
        code = best.arm.code
        log["candidate_sha256"] = sha256(emit(task.op, code).encode()).hexdigest()
        log["sanitizers"] = []
        for j, tool in enumerate(("memcheck", "racecheck", "initcheck", "synccheck")):
            proof = fresh(task, code, 7001 + j, device, tool, scratch)
            if proof["device"] != target.name or len(proof["cases"]) != 11:
                return keep("wrong sanitizer device or missing case")
            log["sanitizers"].append(proof)
        log["independent"] = proof = fresh(task, code, 9001, device, None, scratch)
        if (
            proof["device"] != target.name
            or len(proof["cases"]) != 11
            or not compare(proof["timing_us"], alpha=0.025, require_vendor=True)["passes"]
        ):
            return keep("independent build missed margin")
        final = compile_kernel(task.op, code)

        def selected(x, y):
            if any(
                getattr(t, "requires_grad", True)
                or getattr(t, "dtype", None) != torch.float32
                or not t.is_cuda
                or t.device.index != device
                or not valid_layout(t, shape, task.stride)
                for t, shape in zip((x, y), shapes(task))
            ):
                return existing(x, y)
            if torch.cuda.current_device() != device or torch.is_autocast_enabled():
                return existing(x, y)
            return launch(final, code, task, x, y)

        x, y = inputs(task, 9863, 4)
        ref = oracle(task, x, y)
        for fn in [*functions.values(), selected]:
            check(task, fn, x, y, ref)
        log["dispatch"] = dispatch(selected, x, y)
        log["timing_us"] = times = timed(dict(functions, generated=selected), x, y, 41, 4021)
        if not compare(times, alpha=0.025, require_vendor=True)["passes"]:
            return keep("confirmation missed margin")
        log.update(schedule=code, wall_s=time.monotonic() - start)
        return Result(selected, "generated", log, emit(task.op, code))
    except Exception as error:
        return keep("gate failed: " + type(error).__name__)


if __name__ == "__main__":
    child(
        Task(**json.loads(sys.argv[1])),
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        bool(int(sys.argv[5])),
    )
