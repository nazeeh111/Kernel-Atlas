"""Offline model lane. Only schedule IDs cross from text generation to execution."""

from __future__ import annotations

import re
import string
import subprocess
import time
from pathlib import Path

from .core import OPS, SCHEDULES, digest, file_hash, read, save

QWEN = "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"
LETTERS = dict(zip(SCHEDULES, string.ascii_uppercase))
CODES = {letter: key for key, letter in LETTERS.items()}
MODEL_POLICIES = ("minimal", "portfolio", "evolution", "atlas")


def prompt(device, op, policy, history=(), shortlist=()):
    """One choice per family and round, shared across shapes within that family."""
    if op not in OPS or policy not in MODEL_POLICIES:
        raise ValueError("unknown query")
    directions = {
        "minimal": "Choose a fast schedule.",
        "portfolio": "Choose a lead for parallel trials. Consider adjacent memory accesses and occupancy.",
        "evolution": "Select a parent for mutation. Explore a different block or width if gains stall.",
        "atlas": "Transfer to a new operator. Choose a promising schedule from the shortlist.",
    }
    note = ""
    if history:
        note += (
            " Trials (letter: median speed ratio, 0 failed): "
            + " ".join(f"{LETTERS[code]}:{gain:.2f}" for code, gain in history)
            + "."
        )
    if shortlist:
        label = "Shortlist in predicted order" if policy == "atlas" else "Remaining schedules"
        note += " " + label + ": " + " ".join(LETTERS[k] for k in shortlist) + "."
    return (
        f"<|im_start|>user\nFP32 {op} on {device}. {directions[policy]} "
        "Threads 64=A-G,128=H-N,256=O-U. Each group uses outputs/lane "
        "1,2p,2s,4p,4s,8p,8s. p=consecutive per lane, s=consecutive across lanes."
        f"{note} One letter. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def request(device, op, policy, history=(), shortlist=()):
    allowed = [LETTERS[k] for k in (shortlist or list(SCHEDULES))]
    if not allowed:
        raise ValueError("empty choice set")
    return dict(
        device=device,
        operator=op,
        policy=policy,
        prompt=prompt(device, op, policy, history, shortlist),
        grammar="root ::= " + " | ".join('"' + letter + '"' for letter in allowed),
        model_sha256=QWEN,
        engine="llama.cpp b13407 CPU",
        temperature=0,
        seed=119,
    )


def parse_meter(log):
    # The sampler count includes prompt acceptance, the final sampled EOS and
    # every decoded output. "eval runs" alone misses the final token.
    def match(tag):
        found = re.findall(
            r"common_perf_print:\s+" + tag + r" time\s*=\s*[\d.]+ ms /\s*(\d+) tokens", log
        )
        if len(found) != 1:
            raise ValueError("missing or ambiguous llama.cpp meter: " + tag)
        return int(found[0])

    tokens = match("samplers")
    inputs = match("prompt eval")
    if not 1 <= tokens - inputs <= 3 or inputs < 1:
        raise ValueError("inconsistent token counts")
    return dict(input=inputs, output_including_eos=tokens - inputs, reasoning=0, total=tokens)


def validate(query, record):
    if record["query"] != query or record["key"] != digest(query):
        raise ValueError("meter/query mismatch")
    if record["status"] != "ok" or record["returncode"] != 0:
        raise ValueError("unsuccessful model call")
    if parse_meter(record["meter_log"]) != record["usage"]:
        raise ValueError("altered usage")
    if record["answer"] not in CODES or ('"' + record["answer"] + '"') not in query["grammar"]:
        raise ValueError("invalid schedule ID")
    return CODES[record["answer"]]


class Model:
    def __init__(self, directory, executable=None, weights=None):
        self.folder = Path(directory)
        self.executable, self.weights = executable, weights
        if executable:
            if not weights or file_hash(weights) != QWEN:
                raise ValueError("wrong model content")
            self.folder.mkdir(parents=True, exist_ok=True)

    def ask(self, query):
        key = digest(query)
        dest = self.folder / (key + ".json")
        if not dest.is_file():
            if not self.executable:
                raise FileNotFoundError(f"no recorded proposal for {key}")
            cmd = [
                str(self.executable),
                "-m",
                str(self.weights),
                "--device",
                "none",
                "-ngl",
                "0",
                "--fit",
                "off",
                "--no-op-offload",
                "--no-kv-offload",
                "--no-warmup",
                "--offline",
                "-t",
                "2",
                "-tb",
                "2",
                "--perf",
                "-s",
                str(query["seed"]),
                "--temp",
                "0",
                "--no-display-prompt",
                "-no-cnv",
                "-c",
                "1024",
                "-n",
                "3",
                "--grammar",
                query["grammar"],
                "-p",
                query["prompt"],
            ]
            start = time.monotonic()
            attempt = dict(key=key, query=query, status="failed", returncode=None, usage=None)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
                log = "\n".join(
                    line.split("common_perf_print:")[-1].strip()
                    for line in proc.stderr.splitlines()
                    if "common_perf_print:" in line
                )
                log = "\n".join("common_perf_print:  " + line for line in log.splitlines())
                answer = proc.stdout.split("[end of text]")[0].strip()
                attempt.update(
                    returncode=proc.returncode,
                    meter_log=log,
                    answer=answer if answer in CODES else None,
                )
                attempt["usage"] = parse_meter(log)
                validate(query, dict(attempt, status="ok"))
                attempt["status"] = "ok"
            finally:
                attempt["elapsed_s"] = time.monotonic() - start
                save(dest, attempt)
        record = read(dest)
        return validate(query, record), record
