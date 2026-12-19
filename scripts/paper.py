"""Create a flat arXiv source archive and compile exactly its extracted bytes.

Bundle creation needs Python 3.11+. Verification also needs pdfLaTeX, pypdf and
(optionally) pdftoppm. Use an empty build directory for an independent build.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
EPOCH = 1797638400  # Fixed build epoch, 19 December 2026, independent of access logs.


def source_files(base=ROOT / "paper"):
    files = {}
    pending = ["main.tex"]
    while pending:
        name = pending.pop()
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".tex":
            raise ValueError("unexpected input " + name)
        if name in files:
            raise ValueError("multiple inputs of " + name)
        candidate = base / name
        if not candidate.is_file() or candidate.resolve() != base.resolve() / name:
            raise ValueError("missing or redirected source " + name)
        content = candidate.read_bytes()
        text = content.decode("utf-8")
        if re.search(r"\\(?:write18|openout|includegraphics|include)\b", text):
            raise ValueError("outside the standalone source format")
        for key in re.findall(r"\\input\{([^}]+)\}", text):
            if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+(?:\.tex)?", key):
                raise ValueError("unsupported TeX input " + key)
            pending.append(key if key.endswith(".tex") else key + ".tex")
        files[name] = content
    combined = b"\n".join(files.values()).decode()
    entries = re.findall(r"\\bibitem\{([^}]+)\}", combined)
    keys = set(entries)
    if len(entries) != len(keys):
        raise ValueError("duplicate bibliography keys")
    used = {
        ref
        for cites in re.findall(r"\\cite\{([^}]+)\}", combined)
        for ref in cites.split(",")
    }
    if not keys or used != keys:
        raise ValueError("reference set mismatch " + repr(keys ^ used))
    if (
        combined.count(r"\begin{abstract}") != 1
        or combined.count(r"\begin{document}") != 1
    ):
        raise ValueError("missing abstract or ambiguous main document")
    if re.search(
        r"(?:[/\\](?:Users|home|private[/\\](?:tmp|var))[/\\]|TODO|FIXME|\?\?)",
        combined,
    ):
        raise ValueError("source is not release ready")
    return files


def bundle(dest, base=ROOT / "paper"):
    material = source_files(base)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with (
        dest.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for name, data in sorted(material.items()):
            record = tarfile.TarInfo(name)
            record.size = len(data)
            record.mode = 0o644
            record.mtime = EPOCH
            tar.addfile(record, io.BytesIO(data))
    return material


def unpack(dest, work, expected):
    if work.exists() and any(work.iterdir()):
        raise ValueError("use a new, empty build directory")
    work.mkdir(exist_ok=True, parents=True)
    seen = set()
    with tarfile.open(dest, "r:gz") as tar:
        for item in tar:
            if item.name not in expected or not item.isfile() or item.name in seen:
                raise ValueError("invalid or duplicate source")
            seen.add(item.name)
            path = work / item.name
            path.parent.mkdir(exist_ok=True, parents=True)
            data = tar.extractfile(item).read()
            if data != expected[item.name]:
                raise ValueError("changed archive member")
            path.write_bytes(data)
    if seen != expected.keys() or source_files(work) != expected:
        raise ValueError("incomplete archive")


def inspect(pdf):
    from pypdf import PdfReader

    reader = PdfReader(pdf)
    if reader.metadata.author or reader.is_encrypted:
        raise ValueError("unexpected author or encryption")
    title = reader.metadata.title
    if not isinstance(title, str) or not title.strip():
        raise ValueError("missing paper title")
    body = b"\n".join(source_files().values()).decode("utf-8")
    expected = set(re.findall(r"\\href\{([^}]+)\}", body))
    if any(not address.startswith("https://") for address in expected):
        raise ValueError("non-public paper link")
    uris = set()
    fonts = set()
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if len(text) < 120 or "??" in text:
            raise ValueError("inspect page " + str(number))
        for a in page.get("/Annots", []):
            action = a.get_object().get("/A")
            if action and "/URI" in action:
                uris.add(str(action["/URI"]))
        resources = page["/Resources"].get_object()
        for f in resources["/Font"].get_object().values():
            obj = f.get_object()
            if obj["/Subtype"] == "/Type3":
                raise ValueError("bitmap font")
            desc = obj["/FontDescriptor"].get_object()
            if not any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3")):
                raise ValueError("missing embedded font")
            fonts.add(obj["/BaseFont"].split("+")[-1])
        pages.append(
            {
                "number": number,
                "characters": len(text),
                "first": text[:55],
                "last": text[-55:],
            }
        )
    if uris != expected:
        raise ValueError("changed publication link " + repr(uris ^ expected))
    return {
        "references": body.count(r"\bibitem{"),
        "distinct_external_links": len(uris),
        "pages": pages,
        "fonts": sorted(fonts),
        "title": str(title),
        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }


def compile_archive(dest, work, output, *, render=False):
    unpack(dest, work, source_files())
    env = dict(
        os.environ, SOURCE_DATE_EPOCH=str(EPOCH), FORCE_SOURCE_DATE="1", TZ="UTC"
    )
    for i in range(3):
        with (work / f"pass{i + 1}.txt").open("wb") as capture:
            subprocess.run(
                [
                    "pdflatex",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "main.tex",
                ],
                cwd=work,
                env=env,
                stdout=capture,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=900,
            )
    log = (work / "main.log").read_text(errors="replace")
    bad = [
        line
        for line in log.splitlines()
        if re.search(
            r"Overfull \\[hv]box|LaTeX Warning|^!|undefined references|multiply defined|destination with the same identifier|Missing character",
            line,
        )
    ]
    if bad:
        raise ValueError(bad)
    report = inspect(work / "main.pdf")
    report["archive_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (work / "checks.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    if render:
        folder = work / "pages"
        folder.mkdir()
        cfg = work / "fonts.conf"
        cache = work / "font-cache"
        cache.mkdir()
        cfg.write_text(
            "<fontconfig><cachedir>"
            + escape(str(cache.resolve()))
            + "</cachedir></fontconfig>"
        )
        subprocess.run(
            ["pdftoppm", "-scale-to", "1152", "-png", "main.pdf", "pages/page"],
            cwd=work,
            env=dict(env, FONTCONFIG_FILE=str(cfg.resolve())),
            check=True,
            timeout=1200,
        )
        if len(list(folder.glob("page-*.png"))) != len(report["pages"]):
            raise ValueError("incomplete page render")
    output.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(work / "main.pdf", output)
    print(
        len(report["pages"]),
        "pages",
        len(report["fonts"]),
        "embedded fonts",
        report["sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--work", type=Path)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    print(len(bundle(args.bundle)), "source files", flush=True)
    if args.pdf:
        if not args.work:
            p.error("--work is required to build")
        compile_archive(args.bundle, args.work.resolve(), args.pdf, render=args.render)
