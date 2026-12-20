# Which saved checkpoints fit an equal budget?

The main comparison uses common per-task caps and records what each
trajectory actually spent. This secondary view asks a different question.
If everyone received the budgeted policy's planning allowance of 283
worker-seconds, which complete prefixes fit? How often did a search use
more than its planned share?

Use the already available source case, all 23 draws and each of the 17
policies. Require both the common token ceiling and the common worker
ceiling. The fixed ceiling is 283 worker-seconds and 6,144 tokens, the
six-family maximum at 16. The earlier prefix limits still apply. In a
second comparison give every method the same ceilings of half the
worker and token charges of the strongest fixed agent at 16 on that draw.
This latter view uses one actual reference point for both limits.

Retain the latest affordable checkpoint in 4, 8, 16 order, regardless of
quality. Check that the prices increase or stay level as checkpoints
advance. Keep the incumbent on every task when no checkpoint fits.
Record each such case explicitly. Use 1 for speed and zero admissions.
The complete bill, including attempted later checkpoints, remains in the
study. No failed or excessive work is forgiven.

These comparisons are feasibility calculations on observed prefixes. A
real controller would need a bound on the next purchase. Finding the last
affordable prefix in hindsight does not constitute a policy that enforced
that bound. Report quality, coverage, the cap distribution and the cost of
all later work separately. An earlier point that fits cannot turn a failed
primary simulation into a pass. The resource unit is a modeled worker-second.
