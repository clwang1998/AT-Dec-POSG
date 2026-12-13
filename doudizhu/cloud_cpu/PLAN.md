# Cloud CPU development handoff

This is a source snapshot, **not a job queue**. The archived jobs below are closed.
Pulling, building or validating this branch must not launch or repeat them. A new
study needs a new ID, untouched generated-development seeds, an explicit budget,
and a separate private receipt. Never inspect or use held-out final deals.

## What is pinned

Base: `a579a8957accedec89dd97a419d07e889becb232`. The three files preserve the executed
runner bytes (original name: `run.py`). They are scripts with top-level side
effects. Do not import them for preflight.

| Runner | Manifest | Scope | Distinct development stages (deals) |
|---|---|---|---|
| [02b.py](02b.py) | [search.sha256](search.sha256) | Mirrored full-head search; unguided vs teacher guidance plus rules | guide 8, search 24, gate 24, check 64 |
| [02c.py](02c.py) | [search.sha256](search.sha256) | Low-dimensional network correction, rule features and their combination | guide 32, search 64, gate 96, check 256 |
| [02d.py](02d.py) | [transfer.sha256](transfer.sha256) | Frozen cross-opponent check; no optimization | check 256 |

All games use fixed seats, not bidding. WP and ADP name two DouZero opponents;
report both win probability and team score against each. For 02D the last three
inputs come from [the pinned DouZero ResNet baseline](https://github.com/RuBP17/AlphaDou/tree/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/best),
**not** the full AlphaDou agent. No new checkpoint is distributed here.

## Handoff and verification

1. Fetch only the named Git ref, verify its full commit, parent and file hashes.
   Inspect the private job ledger first. For a sync, stop after verifying source
   and manifest bytes. Do not download, deserialize or execute models.
2. Execution contract for a separately approved job: isolated non-root Linux CPU
   scratch directory; materialize only the manifest paths from the pinned source
   (external inputs above only when explicitly authorized). Use the eight listed
   Python modules under `doudizhu/DMC` as namespace packages, no extra initializers.
   Verify each SHA-256 before use. Fail closed on missing or nonmatching bytes.
3. In that empty scratch directory the runner expects `run.py`, its manifest
   as `out/inputs.sha256`, and inputs at their listed relative paths. Use a
   CPU-only PyTorch build, NumPy, one thread each for OMP, MKL and OpenBLAS,
   empty `CUDA_VISIBLE_DEVICES` and `AT_DEC_POS_BID_WEIGHTS` pointing to a
   nonexistent file. Keep assertions enabled. The original private launcher
   and audit logs are not part of this source snapshot.
4. Check zero-perturbation action identity before comparing any policy. Use the
   same deals across arms, freeze selection before generating check deals, and
   report role-specific results plus both roles equally weighted. Resample deals,
   not repeated games. Never select a new policy on the check split.
5. Archive the exact code, input digests, seeds, stdout/stderr, exit status, lock
   and checksummed outputs privately. Do not push model files, deals, credentials,
   logs or research drafts to this branch.

## Proposed follow-up (inactive)

Target uncertain landlord choices using training-only paired continuation values.
Compare a compute-matched unguided control, guidance alone and rules alone.
Predeclare a joint win/score gate and confidence criterion, report adverse tails
and reject inconclusive updates. Do not change deployment inputs or the original
baseline. This plan does not schedule any computation.

Method references: [Guided ES](https://proceedings.mlr.press/v97/maheswaranathan19a.html)
and [Qiu et al.](https://proceedings.mlr.press/v306/qiu26f.html).
