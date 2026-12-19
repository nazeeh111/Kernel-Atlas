# Plan a batch of kernel measurements

The [budgeted optimizer](../challenge/chooser.py) can buy one local measurement for each task before it decides which shapes need more exploration. It learns from paired timings across shapes of the same operator. It reserves part of the allowance for repeated confirmation and can discard every proposal. The measurement interface uses only the Python standard library.

## Try it with a real search transcript

Run from a checkout with Python 3.11 or newer. The example observations come from the registered W6600 development simulation.

```sh
python3 scripts/batch.py --demo --prefix 0 --out scratch/first
python3 scripts/batch.py --request examples/batch-one.json --out scratch/next
python3 scripts/batch.py --demo --out scratch/complete
```

1. The first request is a weighted sum with 1,536 rows and 2,048 columns. The planner emits [the CUDA template](../kernels/lane.cuh) specialized to 128 threads and four striped outputs per lane. The launch uses 6,144 blocks.
2. [The second input](../examples/batch-one.json) includes the first observation. The next proposal is a transpose. Both commands write the requested CUDA file alongside `decision.json`.
3. The complete replay checks all 93 choices, including nine failed trials and every nomination at the three checkpoints. The 189.02 worker-seconds visible to the planner cover preparation and discovery. The simulator separately charged the confirmation and scoring work, bringing the final bill to 286.99 seconds. See [the original trajectory](../traces/challenge/development/46117-283-35.json.gz).

The demonstration also writes `example-request.json` for the requested prefix. Try any prefix from 0 to 93. It always replays the same selection, without new inference, networking or a GPU.

## Supply measurements

Start with this small **illustrative** document. Change the descriptors, setup charge, expected compilation time and allowance to match the evaluation service.

```json
{
  "device": {"name":"new-board","vendor":"NVIDIA","bandwidth":900,"fp32":31,"wave":32},
  "tasks": [
    {"op":"bias_relu","rows":383,"cols":1023,"stride":2},
    {"op":"bias_relu","rows":512,"cols":1024}
  ],
  "setup_s": 5.1,
  "mean_build_s": 1.3,
  "allowance_s": 20,
  "sources": "simulation",
  "history": []
}
```

`bandwidth` uses decimal GB/s and `fp32` uses TFLOP/s. The two timing inputs are seconds. Setup covers all reference builds. The allowance is a planning estimate. Initial exploration, compile failures and real confirmation costs can exceed this estimate. Use the [optional paired cost check](budget.md) before issuing a trial. Enforce both quoted limits in the measurement service.

Run `python3 scripts/batch.py --request jobs.json --out scratch/offer`. Verify the emitted SHA-256 against the request and observe the [FP32 and launch contract](../kernels/README.md). To request a subsequent choice, append one entry to `history` and repeat the command. The following row shows the **format only**. Supply the actual ticket and times from the current request.

```json
{
  "ticket": "copy the exact ticket from decision.json",
  "duration_s": 1.4,
  "failed": false,
  "timing_us": {
    "vendor": [11,10,12,10,11,10,11],
    "compiled": [10,9,11,9,10,9,10],
    "generated": [9,8,10,8,9,8,9]
  }
}
```

Each column of the three seven-element vectors is one randomized, synchronized triplet in microseconds. Charge the full worker cost of the request in seconds. If compilation, validation or timing fails, record the ticket, positive duration and `"failed": true`. Omit the timing object. Failed attempts consume a slot. A ticket binds the protocol, request, program and earlier history. It cannot establish who collected a measurement or prove that the code ran.

For a cold start set `sources` to an empty list. To use caller measurements supply a list of source objects. Each has a `device` descriptor and a nonempty `observations` list. Each observation has a `task` specification, a schedule `code` and a `ratio` of incumbent to candidate duration. Use JSON `null` for a failed source. Device names must be distinct and refer to the actual source boards. The bundled simulation archive is only a ranking prior.

## Read the result

The phase is either `measure` or `discovery complete`. A completed trace contains the ordered purchases, predicted gains, uncertainty, and per-task offers at caps 4, 8 and 16. A null offer is a discard. Earlier nominations remain provisional. This program never loads or runs user-submitted code. Its GPU action stays `keep` for every transcript. The [separate live entry point](runtime.md) uses its own single-task search and requires independent CUDA checks before replacing any callable.
