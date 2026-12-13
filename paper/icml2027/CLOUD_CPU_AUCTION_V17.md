# Bounded handoff: rational auction reader only

Status: prepared; no execution receipt. For an explicitly approved isolated source branch and bound Codex Cloud CPU only. This is a reader check, not permission for training, publication or any access to decks, earlier jobs, author data or other branches.

## Input contract

- The dispatch must supply a full 40-hex Git SHA separately. Fetch that exact commit from the approved branch. Require a clean checkout and HEAD equal to the dispatched SHA, and fail closed on any mismatch. Neither a moving branch name nor a copied prompt is provenance.
- Relative to base `a579a8957accedec89dd97a419d07e889becb232`, only this handoff, `paper/icml2027/reviewer_artifact/AUCTION.md` and `paper/icml2027/reviewer_artifact/auction_exact.py` should differ. The base does not contain this reader. Only the two reader files and this instruction file are inputs. Do not access data, other project sources, credentials, historical receipts, or any withheld fixtures.
- Verify SHA-256 of the reader: `32375b88a2262d8687f22021765440619829ab2c77bfc1056d746097131aa116`. Verify the score sheet: `886c712a00736026844f957419cc695bd76afb76ba6d928dd01fe3829a86640b`. Use an already available Python 3.10+; standard library only. No dependency installs, GPU, external services or additional spend.

## Execution only after authorization

From the checkout root, use one invocation of `python3 -I -B paper/icml2027/reviewer_artifact/auction_exact.py`. Bound wall time to 60 seconds. Capture stdout, stderr and process exit separately in an isolated private task output directory. Preserve original bytes even on failure. Record cloud task identifier, CPU/OS, Python version, dispatched and observed commit, file hashes, start/end UTC, before/after status and raw-stream hashes. Stop if anything fails or is missing. No rerun to force a pass, no public upload, no PR.

## Interpretation

Require exact rational optima 40/3 (00), 50/3 (10), 35/3 (11); public opening (1/2, 0); all four pure openings worth 10 with best continuation; and route 01 witness scores (280,600,280,600)/27 in the order PP, PD, DP, DD. Preserve tied policies. The 01 upper bound depends on a separate human algebraic argument: the program only checks the last square identity and the mixed witness. This check is not an OpenSpiel engine test, learned-policy comparison, independent validation of the guessing-game theorem, or a release of any other experiment.
