"""Collect device and meter capabilities without exposing serials, user paths or secrets."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import save


def cli(*argv):
    if not shutil.which(argv[0]):
        return None
    try:
        result = subprocess.run(list(argv), capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def metal():
    if platform.system() != "Darwin":
        return None
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    metal.MTLCopyAllDevices.restype = ctypes.c_void_p
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None
    devices = metal.MTLCopyAllDevices()
    n = cf.CFArrayGetCount(devices) if devices else 0
    if devices:
        cf.CFRelease(devices)
    report = cli("system_profiler", "SPDisplaysDataType", "-json")
    display = json.loads(report).get("SPDisplaysDataType", []) if report else []
    return dict(
        device_count=n,
        default_device=bool(metal.MTLCreateSystemDefaultDevice()),
        os_gpu=[
            {"chip": d.get("sppci_model") or d.get("_name"), "cores": d.get("sppci_cores")}
            for d in display
        ],
    )


def inventory():
    devices = cli(
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader",
    )
    tools = {
        t: bool(shutil.which(t))
        for t in (
            "nvidia-smi",
            "nvcc",
            "compute-sanitizer",
            "rocm-smi",
            "hipcc",
            "clang++",
            "squeue",
            "runpodctl",
            "modal",
        )
    }
    clocks = dict(
        host_wall="time.monotonic",
        gpu_allocation_meter="requires external allocation record",
        model="llama.cpp prompt and sampler counters when configured",
    )
    return dict(
        os=platform.system(),
        os_version=platform.mac_ver()[0]
        if platform.system() == "Darwin"
        else platform.release().split("-")[0],
        cpu_arch=platform.machine(),
        python=platform.python_version(),
        compiler=(cli("clang++", "--version") or "").splitlines()[:1],
        metal=metal(),
        nvidia_devices=devices.splitlines() if devices else [],
        tools=tools,
        meters=clocks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    info = inventory()
    if args.out:
        save(args.out, info)
    print(json.dumps(info, indent=2))
