"""Independent functional replay of the Clang CUDA device IR.

No GPU queue or clock is required. This route is valid only for the supplied
lane-local kernels. Reject barriers, atomics, address spaces and unhandled calls.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

from .core import OPS, ROOT, SCHEDULES, emit, file_hash
from .host import evaluate, hidden


def identifier(op, code):
    if op not in OPS or code not in SCHEDULES:
        raise ValueError("unsupported kernel")
    return f"atlas_{op}_{code}"


def unit(pairs):
    units = []
    for op, code in pairs:
        name = identifier(op, code)
        # The only edits to each emitted CUDA unit are symbol isolation and macro cleanup.
        text = emit(op, code).replace("atlas_generated", name).replace("atlas_lane", name + "_lane")
        units.append(
            text
            + "\n"
            + "\n".join("#undef " + k for k in ("ATLAS_FN", "OP", "BLOCK", "WIDTH", "STRIPED"))
        )
    return "\n".join(units) + "\n"


def lower_to_host(ir, pairs):
    if 'target triple = "nvptx64-nvidia-cuda"' not in ir:
        raise ValueError("CUDA device IR required")
    if re.search(r"\b(atom(ic|ics|icrmw)|cmpxchg|addrspace|barrier|fence)\b", ir):
        raise ValueError("unsupported thread interaction")
    lines = []
    found = set()
    for line in ir.splitlines():
        if line.startswith(("target ", "!nvvm.annotations", "declare ")) and (
            line.startswith("target ")
            or line.startswith("!nvvm.annotations")
            or "@llvm.nvvm.read.ptx.sreg." in line
        ):
            continue
        if line.startswith("define "):
            symbol = re.search(r"ptx_kernel void @([a-z0-9_]+)\(", line)
            if symbol is None:
                raise ValueError("unexpected device function")
            found.add(symbol[1])
            line = line.replace("ptx_kernel void", "void")
            pos = line.rindex(")")
            line = line[:pos] + ", i32 %group, i32 %lane" + line[pos:]
        if "@llvm.nvvm.read.ptx.sreg." in line:
            var = re.search(r"^\s*(%[\w.]+) = .*@llvm.nvvm.read.ptx.sreg.(ctaid|tid).x\(\)", line)
            if var is None:
                raise ValueError("unsupported CUDA register")
            line = "  " + var[1] + " = add i32 0, " + ("%group" if var[2] == "ctaid" else "%lane")
        line = re.sub(r' "(target-cpu|target-features|uniform-work-group-size)"="[^"]+"', "", line)
        if "@llvm.nvvm." in line or "@__nv_" in line.replace("@__nv_expf(", "@expf("):
            raise ValueError("unsupported device operation")
        lines.append(line.replace("@__nv_expf(", "@expf("))
    expected = {identifier(*pair) for pair in pairs}
    if found != expected:
        raise ValueError("entry point mismatch")
    return "\n".join(lines) + "\n"


def bridge(pairs):
    decls, registry = [], []
    for op, code in pairs:
        name = identifier(op, code)
        entry = OPS.index(op)
        s = SCHEDULES[code]
        seq = ((entry * 512 + s.block) * 16 + s.width) * 2 + s.striped
        decls.append(
            f'extern "C" void {name}(const float*,const float*,float*,int,int,int,int,int,int);'
        )
        extent = s.block * s.width
        registry.append(f'''{{{entry},"{code}",[](const float* a,const float* b,float* c,int m,int n,int k,int s) {{
            for(int g=0;g<(m*n+{extent}-1)/{extent};g++)
              for(int l=0;l<{s.block};++l) {name}(a,b,c,m,n,k,s,g,l);
            launched={seq};
        }}}},''')
    return "\n".join(decls), "\n".join(registry)


def compile_ir(pairs, directory, llc=None):
    """Fresh device compilation. Emit optional PTX before adapting IR for CPU checks."""
    pairs = sorted(set(pairs))
    if not pairs:
        raise ValueError("no proposed kernels")
    work = Path(directory).resolve()
    work.mkdir(parents=True, exist_ok=True)
    clang = shutil.which("clang++")
    if not clang:
        raise RuntimeError("Clang with the CUDA front end required")
    (work / "kernels.cu").write_text(unit(pairs))
    start = time.monotonic()
    device_flags = [
        "-std=c++17",
        "-x",
        "cuda",
        "--cuda-device-only",
        "-nocudainc",
        "-nocudalib",
        "--cuda-gpu-arch=sm_80",
        "-O2",
        "-ffp-contract=off",
        "-S",
        "-emit-llvm",
    ]
    subprocess.run(
        [
            clang,
            *device_flags,
            "-include",
            str(ROOT / "kernels/frontend.h"),
            "kernels.cu",
            "-o",
            "device.ll",
        ],
        cwd=work,
        check=True,
        timeout=1200,
    )
    ir = (work / "device.ll").read_text()
    kernels = len(re.findall(r"define .*ptx_kernel void @", ir))
    info = dict(
        engine="clang-cuda-device-ir",
        flags=device_flags,
        kernels=kernels,
        compiler=subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
        sdk_shim=file_hash(ROOT / "kernels/frontend.h"),
        unit=file_hash(work / "kernels.cu"),
        ir=file_hash(work / "device.ll"),
    )
    if llc:
        llc = Path(llc).resolve()
        subprocess.run(
            [
                str(llc),
                "-march=nvptx64",
                "-mcpu=sm_80",
                "-mattr=+ptx70",
                "-O2",
                "device.ll",
                "-o",
                "kernels.ptx",
            ],
            cwd=work,
            check=True,
            timeout=1200,
        )
        ptx = (work / "kernels.ptx").read_text()
        if any(f".entry {identifier(*pair)}(" not in ptx for pair in pairs):
            raise ValueError("missing PTX dispatch")
        info.update(
            ptx=file_hash(work / "kernels.ptx"),
            ptx_compiler=file_hash(llc),
            ptx_externals=sorted(set(re.findall(r"__nv_\w+", ptx))),
        )
    native = lower_to_host(ir, pairs)
    decls, entries = bridge(pairs)
    (work / "host.ll").write_text(native)
    (work / "prototypes.h").write_text(decls)
    (work / "registry.inc").write_text(entries)
    subprocess.run(
        [clang, "-O2", "-Wno-override-module", "-c", "host.ll", "-o", "lanes.o"],
        cwd=work,
        check=True,
        timeout=1200,
    )
    flags = [
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-I.",
        "-include",
        "prototypes.h",
    ]
    if platform.system() == "Darwin":
        flags += ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    subprocess.run(
        [clang, *flags, str(ROOT / "kernels/host.cpp"), "lanes.o", "-o", "replay"],
        cwd=work,
        check=True,
        timeout=1200,
    )
    info.update(
        bridge=file_hash(work / "registry.inc"),
        host_ir=file_hash(work / "host.ll"),
        binary=file_hash(work / "replay"),
        build_s=time.monotonic() - start,
    )
    return work / "replay", info


def confirm(pairs, seed, out, extra=(), llc=None):
    exe, build = compile_ir(pairs, out, llc)
    cases, elapsed = evaluate(exe, [*hidden(pairs, seed), *extra])
    return dict(
        backend="host-adapted CUDA IR", seed=seed, build=build, cases=cases, check_s=elapsed
    )
