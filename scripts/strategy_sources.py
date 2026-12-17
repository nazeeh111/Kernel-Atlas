"""Prepare pinned upstream algorithm modules. The bundled logs need no download.

Copy the original Git blobs for only the Python modules used by the comparison.
Namespace packages omit provider, web server and GPU backend entry points.
No wheel, interpreter, model or upstream source is distributed with this study.
"""

import argparse
import fnmatch
import hashlib
import json
import subprocess
from pathlib import Path

PINS = {
    "openevolve": (
        "algorithmicsuperintelligence/openevolve",
        "3bbae63ca87276e072eef475fbd13a38d9cc3ae0",
        (
            "openevolve/config.py",
            "openevolve/database.py",
            "openevolve/population.py",
            "openevolve/selection.py",
            "openevolve/utils/*.py",
        ),
    ),
    "kernel_tuner": (
        "KernelTuner/kernel_tuner",
        "6fcc11533074b110236ed6d21271b931af797eb5",
        (
            "kernel_tuner/accuracy.py",
            "kernel_tuner/util.py",
            "kernel_tuner/searchspace.py",
            "kernel_tuner/observers/__init__.py",
            "kernel_tuner/observers/observer.py",
            "kernel_tuner/strategies/common.py",
            "kernel_tuner/strategies/hillclimbers.py",
            "kernel_tuner/strategies/greedy_mls.py",
        ),
    ),
    "constraint": (
        "python-constraint/python-constraint",
        "6f333041a313dce2f16b0ed7fa90e7d2f900f610",
        ("constraint/*.py",),
    ),
    "dacite": (
        "konradhalas/dacite",
        "04e1b80901bfe63d20eb22096737ed412266675f",
        ("dacite/*.py",),
    ),
    "pyyaml": (
        "yaml/pyyaml",
        "49790e73684bebad1df05ef8d828fa12f685bffb",
        ("lib/yaml/*.py",),
    ),
}


def git(directory, *args, inputs=None):
    return subprocess.check_output(["git", "-C", str(directory), *args], input=inputs)


def prepare(repo, out, fetch=False):
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new, empty destination")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (upstream, sha, patterns) in PINS.items():
        checkout = repo / name
        if fetch and not checkout.exists():
            checkout.mkdir(parents=True)
            git(checkout, "init", "--bare", "--quiet")
            git(checkout, "fetch", "--depth=1", f"https://github.com/{upstream}.git", sha)
        names = git(checkout, "ls-tree", "-r", "--name-only", sha).decode().splitlines()
        paths = sorted({p for pat in patterns for p in names if fnmatch.fnmatchcase(p, pat)})
        if not paths or any(
            not any(fnmatch.fnmatchcase(p, pat) for p in paths) for pat in patterns
        ):
            raise ValueError("upstream module missing")
        listing = "".join(f"{sha}:{p}\n" for p in paths).encode()
        content = git(checkout, "cat-file", "--batch", inputs=listing)
        for path in paths:
            filename = path.removeprefix("lib/")
            dest = out / filename
            if dest.exists() or out.resolve() not in dest.resolve().parents:
                raise ValueError("ambiguous module")
            header, content = content.split(b"\n", 1)
            blob, kind, length = header.split()
            data, content = content[: int(length)], content[int(length) :]
            if (
                kind != b"blob"
                or content[:1] != b"\n"
                or hashlib.sha1(b"blob " + length + b"\0" + data).hexdigest() != blob.decode()
            ):
                raise ValueError("corrupt Git object")
            content = content[1:]
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
            manifest[filename] = hashlib.sha256(data).hexdigest()
        if content:
            raise ValueError("unexpected trailing data")
    print("Prepared", len(manifest), "upstream modules")
    return dict(modules=manifest, repositories={p: sha for p, sha, _ in PINS.values()})


def verify(root, manifest):
    present = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
    if manifest != dict(modules=present, repositories={p: sha for p, sha, _ in PINS.values()}):
        raise ValueError("unexpected upstream sources. Use -B to avoid local bytecode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="download public commits absent locally"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    generated = prepare(args.repositories, args.out, args.fetch)
    if not args.manifest.exists():
        args.manifest.parent.mkdir(exist_ok=True, parents=True)
        args.manifest.write_text(json.dumps(generated, indent=2, sort_keys=True) + "\n")
    verify(args.out, json.loads(args.manifest.read_text()))
