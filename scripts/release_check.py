"""Check a Git tree for unwanted runtime files, private paths and malformed public data."""

import argparse
import gzip
import json
import re
import subprocess
from pathlib import PurePosixPath

BAD = re.compile(
    rb"(/Users/|/private/(?:var|tmp)/|/home/[^/]+/|[A-Za-z]:\\Users\\|"
    rb"gh[pousr]_[a-zA-Z0-9]{25,}|sk-[a-zA-Z0-9]{24,}|"
    rb"BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}|@(?:gmail|outlook)\.com)"
)
EXCLUDE = {".venv", "scratch", "work", "__pycache__", ".stackplus-review", "node_modules"}


def check(args):
    listing = (
        ["git", "ls-files", "-z"]
        if args.staged
        else ["git", "ls-tree", "-r", "-z", "--name-only", args.rev]
    )
    files = [p.decode() for p in subprocess.check_output(listing).split(b"\0") if p]
    issues = []
    seen = set()
    import io

    request = b"".join(
        ((("" if args.staged else args.rev) + ":" + name + "\n").encode()) for name in files
    )
    batch = io.BytesIO(subprocess.check_output(["git", "cat-file", "--batch"], input=request))
    for name in files:
        p = PurePosixPath(name)
        if (
            name in seen
            or set(p.parts) & EXCLUDE
            or p.name.startswith(".env")
            or p.suffix
            in {".pem", ".key", ".so", ".dylib", ".exe", ".gguf", ".pkl", ".zip", ".npz", ".pyc"}
        ):
            issues.append("unwanted file " + name)
        seen.add(name)
        header = batch.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError("non-blob Git object")
        payload = batch.read(int(header[2]))
        if batch.read(1) != b"\n":
            raise ValueError("truncated Git object")
        if name.endswith(".gz"):
            payload = gzip.decompress(payload)
        if name.endswith((".json", ".json.gz")):
            json.loads(payload, parse_constant=lambda n: (_ for _ in ()).throw(ValueError(n)))
        # The search patterns above are the only example credentials in the tree.
        if name != "scripts/release_check.py" and BAD.search(payload):
            issues.append("inspect sensitive text in " + name)
        if len(payload) > 50 * (1 << 20):
            issues.append("oversized member " + name)
    print(len(files), "Git entries checked")
    if issues:
        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--rev", default="HEAD")
    check(parser.parse_args())
