# Check both resource limits before issuing a trial

The [batch policy](batch.md) predicts compilation time. A prediction can miss. In the original W6600 development replay its 283-second planning allowance led to a modeled bill of 286.99 seconds. A service with hard limits needs to account for its current reservations and enforce the maximum duration of each new one.

The [optional preflight](../physical/budget.py) inspects one pending proposal without launching it. It uses the same task, source code, request order and ticket as the planner. A missing statement, incomplete counters or a reservation that exceeds either limit withholds the CUDA file. The outcome is always `gpu_action = keep`. An affordable measurement says nothing about whether its program should replace production code.

## Obtain a request for metering

```sh
python3 -B -m physical.budget --request examples/batch-one.json --out scratch/quote
```

This runs without GPU libraries. With no meter it writes `request-meter.json` and a `decision.json` with `phase = withheld`. It writes no kernel. The bundled example contains a historical simulation. Use your own request and evidence for operational planning.

For an actual batch, copy the meter request to a private location. Keep the policy, request prefix, scope, schema, cap and ticket unchanged. These bind the complete request history and program to the prospective decision. The scope covers the device, ordered tasks and the planner's final 16-attempt checkpoint. Fill the following fields from the scheduler and inference ledger.

| Field | Meaning |
|---|---|
| `reference.method` and `reference.point` | Identifier of the chosen reference agent and its single completed operating point. Use the same point for all resource and quality checks. |
| `reference.allocations` and `reference.inference` | All reservations and logical calls for that reference. |
| `paid.allocations` and `paid.inference` | Cumulative work already spent by this run, including any earlier checks and failures. Paid worker time must cover at least the request's preparation and discovery charges. |
| `next_max.worker_ns` and `next_max.tokens` | Enforceable maxima for the pending ticket across all workers and calls. The time limit must be positive. |
| `reserved.worker_ns` and `reserved.tokens` | Commitments outside the next ticket, including outstanding workers, pending verification, cleanup and other remaining costs. A zero must be explicit. |

An allocation row has the form `{"worker":"gpu-a","start_ns":100,"end_ns":350}`. Use integer nanoseconds and half-open intervals on one clock. Record the entire allocation, including idle portions, preparation, verification, and failed or abandoned jobs. Split an open reservation at the accounting cut and include its remaining maximum in `reserved`. One worker's intervals cannot overlap. Two workers each reserved for a second cost two worker-seconds even if the reservations coincide. Count a shared allocation once per logical method. Keep the scheduler's physical total separately. Include source creation in the cold bill. For a warm bill exclude only an already-paid source archive and report that exclusion.

An inference row has the form `{"id":"run-17","outcome":"completed","input":512,"sampled":80,"reasoning_in_sampled":32}`. Each logical call needs its own ID, including retries and cache replays. Use `completed`, `failed`, `abandoned` or `replayed`. Sampled tokens include the end marker and any reasoning already metered. When a provider counts reasoning separately, include it in `sampled` before passing the row to the checker and report the same reasoning component in `reasoning_in_sampled`. This example costs 592 tokens. Unknown usage stays `null`. An empty list asserts that no calls occurred. Zero versus zero can meet an arithmetic ceiling but saves no tokens.

## Inspect the headroom

```sh
python3 -B -m physical.budget --request "$REQUEST" --meter "$STATEMENT" --out scratch/reservation
```

Use a new output directory. A regenerated proposal is eligible to be written only if, on **each** axis,

$$
C_{\rm paid}+C_{\rm next,max}+C_{\rm reserved}
\le \left\lfloor C_{\rm reference}/2 \right\rfloor .
$$

The decision shows both limits, both remaining balances and any blockers. Beyond the last purchase the usual discovery report has no next ticket. Malformed statements, changed task order, omitted charges, duplicate call IDs and overlapping per-worker intervals are rejected. Preserve the last accepted evidence and investigate the conflict before retrying.

This tool checks the supplied statement arithmetically. It cannot authenticate a provider, detect undeclared work, pick an external reference on the user's behalf, book a worker or kill a job at the limit. A scheduler must revalidate and atomically reserve the quoted resources once per ticket before submission. Update the paid prefix with the measured receipt after completion, including failures. Never substitute a simulated worker charge for a GPU allocation record. Keep the [physical qualification gates](../physical/README.md) separate from this accounting decision.
