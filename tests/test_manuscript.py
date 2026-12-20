"""Package and regenerate study figures without running a compiler or a model."""

from __future__ import annotations

import re
import tarfile
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from atlas.core import ROOT, read
from scripts import evidence_figures, figures, paper, study_figures, thresholds


class Submission(unittest.TestCase):
    def test_tables_rebuild_from_results(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp)
            results = ROOT / "results/test"
            figures.generate(
                read(results / "scenario.json"), read(results / "archive.json"), out
            )
            study_figures.build(
                out,
                ("repeats", "replication", "ada", "challenge"),
                ROOT / "results/adaptive",
            )
            evidence_figures.main(out)
            figures.write(
                out / "scorecard.tex", thresholds.matrix(thresholds.collect())
            )

            def snapshot(path):
                return {p.name: p.read_bytes() for p in path.glob("*.tex")}

            self.assertEqual(snapshot(ROOT / "paper/generated"), snapshot(out))

    def test_release_metadata_roundtrip(self):
        from scripts import artifact

        inspect_pdf = find_spec("pypdf") is not None
        check = artifact.document(pdf=inspect_pdf)
        summary = read(ROOT / "output/paper.json")
        self.assertEqual(check["pdf_sha256"], summary["sha256"])
        self.assertEqual(check["bundle_sha256"], summary["archive_sha256"])
        self.assertEqual(check["inspected_fonts_and_links"], inspect_pdf)
        self.assertEqual(summary["references"], 31)
        self.assertIn("GPU Kernel Probes", summary["title"])

    def test_bundle_exact_contents(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            one = root / "first.tar.gz"
            two = root / "second.tar.gz"
            files = paper.bundle(one)
            paper.bundle(two)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            paper.unpack(one, root / "unpack", files)
            self.assertEqual(
                set(files),
                {
                    str(p.relative_to(ROOT / "paper"))
                    for p in (ROOT / "paper").rglob("*.tex")
                },
            )
            self.assertIn("main.tex", files)
            self.assertEqual(
                len(re.findall(rb"\\bibitem\{", files["references.tex"])), 31
            )
            with tarfile.open(one) as t:
                self.assertTrue(all(m.isfile() and m.mode == 0o644 for m in t))
            changed = dict(files)
            changed["main.tex"] += b" "
            with self.assertRaises(ValueError):
                paper.unpack(one, root / "altered", changed)

    def test_no_credential_file_or_local_dependency(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            entry = root / "main.tex"
            for val in (
                r"\input{../sibling}",
                r"\input{/abs}",
                r"\input{wrong.dat}",
                r"\includegraphics{plot}",
                r"\write18{no}",
                r"\input{main}",
            ):
                with self.subTest(val=val):
                    entry.write_text(val)
                    with self.assertRaises(ValueError):
                        paper.source_files(root)
