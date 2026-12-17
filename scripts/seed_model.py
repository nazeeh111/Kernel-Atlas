"""Precompute the independent development proposals, cached per prompt."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.core import OPS
from atlas.model import Model, request

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("llama")
    p.add_argument("gguf")
    p.add_argument("receipts")
    args = p.parse_args()
    engine = Model(args.receipts, args.llama, args.gguf)
    for op in OPS:
        for name in ("minimal", "portfolio", "evolution"):
            answer, row = engine.ask(request("W6600", op, name))
            print(op, name, answer, row["usage"]["total"], flush=True)
