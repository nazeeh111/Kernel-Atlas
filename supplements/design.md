# Additional comparisons with upstream search code

**Status and timing.** This supplement was designed after the W7800 archive and the primary H100 simulation were opened. Both primary point estimates were known. The primary freeze, reference and four thresholds are unchanged. The additional comparison is diagnostic. Its strategy adapters and inputs have a [separate commitment](lock.json) before either adapter searches the test scenario.

## Common conditions

Use the [frozen simulation](../protocols/freeze.json) on all 24 tasks, seed 1113056202, checkpoints 4, 8 and 16, the same seconds and token caps, both references, two confirmation builds and a disjoint score block. No source labels, probes or training examples are available to either strategy. Each adapter gets a callback returning the seven-triplet discovery ratio, or zero on failure. Each strategy must purchase 16 distinct schedules per task. A request for a cached observation returns the same value without another evaluation. Logs retain the repeated requests. Admission labels are computed separately after sealing all the choices. Reject a run if any prefix violates the original attempt cap, reserve, worker bill or prompt ceiling.

## Pinned implementations

- [Kernel Tuner 1.6.1](https://github.com/KernelTuner/kernel_tuner/tree/6fcc11533074b110236ed6d21271b931af797eb5). Its unmodified `Searchspace`, `greedy_mls.tune`, `CostFunc`, Hamming hill climber and `TuningBudget` control the search. The space contains the three discrete kernel parameters. The duplicate scalar layout at each block size is excluded by a restriction. Use the default greedy restart and random dimension order with a fresh state for each shape. A custom runner returns simulated relative speed. No device backend runs.
- [OpenEvolve 0.4.1](https://github.com/algorithmicsuperintelligence/openevolve/tree/3bbae63ca87276e072eef475fbd13a38d9cc3ae0). Its unmodified `ProgramDatabase` maintains two islands per shape, an archive of up to 12 and a three-by-two map over block size and layout. The population limit of 32 exceeds the trial count. The 50-generation migration interval is never reached. All schedules, including failed candidates with fitness zero, enter the database. The upstream sampler supplies parents and inspirations. A local mutation operator favors one parameter edit from the sampled parent and proximity to the inspirations and the model lead. The same Qwen prompt, grammar and inference meter as the primary evolutionary control supply leads at the three checkpoints. Subsequent prompts receive up to four high-scoring examples among the sampled programs and current leaders. The first query for each family is identical to the primary evolutionary query. Its saved response is charged again to this independent policy. This exercises the upstream population and selection code inside a bounded schedule search. Free-form program generation, provider clients, novelty embeddings, upstream process management and execution of model-generated Python remain outside the comparison.

Use Python 3.12, NumPy 2.3.5 and a fixed Python hash seed for the upstream components. [Module digests](modules.json) bind the original Git blobs. The installation copies only the required modules into an isolated namespace. An explicit guard disables the optional embedding client. Nothing can supply an embedding or request a provider key. The main simulator needs only the Python standard library. Full checks repeat proposal generation with billed local receipts. Evaluation-only checks replay and reprice the saved choices without any upstream dependencies.

## Reproduction

Run from the checkout root. Use a fresh environment containing NumPy 2.3.5 for the optional upstream run. Creating the module directory with `--fetch` downloads five pinned public commits. Omit that flag when the Git objects are already available. Use a new empty destination as shown.

```sh
python3 scripts/controls.py report --traces traces/supplement --out scratch/repriced.json
python3 scripts/strategy_sources.py --fetch --repositories scratch/objects \
  --out scratch/modules --manifest supplements/modules.json
PYTHONHASHSEED=0 python3 -B scripts/controls.py report --modules scratch/modules \
  --traces traces/supplement --out scratch/upstream-replay.json
```

The third command re-generates both trajectories, checks original proposal receipts, and repeats the PTX interpreter on every checkpoint. A fresh run from the same local proposals is also possible.

```sh
PYTHONHASHSEED=0 python3 -B scripts/controls.py search --modules scratch/modules \
  --meter traces/supplement/receipts --out scratch/extra --work scratch/extra-work
python3 scripts/controls.py rebuild --traces scratch/extra --work scratch/extra-build --llc /path/to/llc
python3 scripts/controls.py report --traces scratch/extra --out scratch/extra-report.json
```

For new inference, use a separate empty meter directory, a local llama.cpp b13407 executable via `--llama` and the pinned quantized model via `--gguf`. New timings and compiler identities can differ. Any different model choice defines a new trace. These commands do not authorize a physical GPU result.
