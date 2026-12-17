# Reproducing the report

Use `python3 scripts/report.py --out scratch/report`. Add `--full` to repeat the decisions and the assembly checks from the saved inputs. The default phase is test. Use `--phase development` for the validation set.

The [frozen driver](../scripts/analyze.py) replays every raw episode correctly. It then compares a list generated from sorted JSON keys to a list generated in protocol order. Those orders differ, so it stops at the first family label. The development repeat exposed this after the freeze had been pushed. The [report driver](../scripts/report.py) checks the exact set of family keys, restores the protocol order and applies the same strict comparison. The list preserves all four families and all 27 operating points. The only code difference is the insertion directly above the archive summary comparison. No search, timing, margin, admission, sample, model, budget or arithmetic formula changes. The original file stays in place for byte-level verification against the [manifest](../protocols/freeze.json).

Run `git diff --no-index scripts/analyze.py scripts/report.py` to inspect the insertion. Git returns 1 for a visible difference.

## Reading multiline cache records

The held-out W7800 cache gives some measurement objects multiple lines. The original streaming extractor expected one object per line. [The whole-object reader](../scripts/import_panel.py) checks the same frozen blob IDs, parameter keys, shape and per-record validation. It rejects duplicate keys. Reimporting every earlier device with this reader reproduced all [20 source and development panel digests](../traces/replay/import-check.json). A repetition also reproduced [the four target digests](../traces/replay/target-input-check.json).

A separate reader uses Git itself for the object identities, reconstructs the eligible A100 key lists and checks every timing vector, component charge and failure status. Its [audit record](../traces/replay/input-audit.json) covers 3,456 configurations with 108,745 raw timing values in the public subset. The seven W7800 compilation failures remain in the denominator. To recheck against the upstream files, run the following from the repository root. Omit `--fetch` for an existing local cache.

```sh
python3 scripts/import_panel.py --raw scratch/cache --fetch --compare --out scratch/panels
python3 scripts/import_panel.py --raw scratch/cache --fetch --compare --target --out scratch/panels
python3 scripts/audit_inputs.py --raw scratch/cache --out scratch/rechecked.json
```
