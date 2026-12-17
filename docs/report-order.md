# Reproducing the report

Use `python3 scripts/report.py --out scratch/report`. Add `--full` to repeat the decisions and the assembly checks from the saved inputs. The default phase is test. Use `--phase development` for the validation set.

The [frozen driver](../scripts/analyze.py) replays every raw episode correctly. It then compares a list generated from sorted JSON keys to a list generated in protocol order. Those orders differ, so it stops at the first family label. The development repeat exposed this after the freeze had been pushed. The [report driver](../scripts/report.py) checks the exact set of family keys, restores the protocol order and applies the same strict comparison. The list preserves all four families and all 27 operating points. The only code difference is the insertion directly above the archive summary comparison. No search, timing, margin, admission, sample, model, budget or arithmetic formula changes. The original file stays in place for byte-level verification against the [manifest](../protocols/freeze.json).

Run `git diff --no-index scripts/analyze.py scripts/report.py` to inspect the insertion. Git returns 1 for a visible difference.
