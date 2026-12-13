# Restricted auction: independent arithmetic and strategy evaluation

This is a mathematical example, not a trained-policy result. It is a restriction of the contested four-seat Tiny Bridge auction described in the paper, not the unconstrained game. The two deals have masses 2/3 and 1/3; this is not the engine's standard deal distribution. Only route 11 retains ordinary bid visibility. The other routes are counterfactual observation rules.

Each player holds one heart and one spade. South has both jacks and East both queens. North and West have the aces and kings in A, reversed in B. Following suit makes both tricks go to the aces. West and every player after South's first decision must pass. North bids one heart (L) or two hearts (H); East passes (P) or doubles (D); South passes to keep the bid or switches to two no-trump (NT). The latter clears any double. East and West get the negative of the following raw scores:

| North | East | South | A | B |
|---|---|---|---:|---:|
| L | P | keep | 20 | −20 |
| L | D | keep | 40 | −40 |
| H | P | keep | 30 | −40 |
| H | D | keep | 60 | −80 |
| either | either | NT | 35 | −40 |

The two visibility bits indicate who directly sees the opening bid: South first, East second. South always sees P or D. Fixed menus do not leak the opening bid. Local coins are independent. Giving the opponent the deal or a view of its partner's hand changes the game.

## Check by hand

For each opening rule and continuation, evaluate the **entire policy** against each of East's pure maps. East cannot minimize separately in A and B. A two-letter map gives East's actions following L and H, respectively. All entries use the policies specified below, not a reoptimized South for each column.

| Route | P(H given A), P(H given B) | South keeps when | P or PP | PD | DP | D or DD | Minimum |
|---|---|---|---:|---:|---:|---:|---:|
| 00 | 1, 0 | always | 40/3 | — | — | 80/3 | 40/3 |
| 10 | 1, 0 | L or D | 50/3 | — | — | 80/3 | 50/3 |
| 01 | 2/3, 0 | probability 1/3 after P, 1 after D | 280/27 | 600/27 | 280/27 | 600/27 | 280/27 |
| 11 | 1/2, 0 | L | 35/3 | 35/3 | 35/3 | 35/3 | 35/3 |

For 01, masses on (A,L), (B,L), (A,H) are 2/9, 3/9, 4/9. After P, South's expected scores are 30, −100/3 and 100/3 respectively. After D they are 40, −40 and 60. Either East reply over L contributes −40/9. Its two choices over H contribute 400/27 and 240/9. East's minimizing reply over H is P. The upper bound is not obtained by enumerating pure South strategies: see the interior optimum in Appendix D.1.

## Optional rational reader

Run `python3 -B auction_exact.py` with Python 3.10+; no third-party modules, downloads, learned weights or game files. This new reader was prepared by static inspection and has not been executed by the authors. It does not load the archived evidence, implement Tiny Bridge, or test the external scoring engine.

- For 00, 10 and 11 the reader enumerates pure South rules, not pure North strategies. In 10 and 11, South acts separately at every observed bid/reply. In 00, East sees no bid and South can optimize separately against each response under the same prior. Thus in these three routes some deterministic South rule suffices. With that rule fixed, each East map gives an affine upper constraint on the guaranteed value v over the two North probabilities. An optimum exists at a vertex of the hypograph over the unit square. The reader intersects all triples of boundary planes in rational arithmetic and filters using the original payoff function.
- For 01 the reader checks a mixed witness and the final square identity, **not** the reduction to that identity. In Appendix D.1 after taking y=d=1, x≥1 gives nonpositive surplus. On [0,1] multiply by the positive denominator: 10(4−3x)−90x(1−x)=10(3x−2)². Neither the archived 52 values nor the new reader constitutes a proof of the other manuscript results.
- For 11 the function `public_gap` accepts two exact opening probabilities and four exact keep probabilities keyed by (bid, reply). It returns worst return, opening loss, and continuation loss without using posterior ratios on unoccupied branches. Supply integers or fractions, not rounded frequency estimates. A true policy must already respect the observation restrictions; the arithmetic cannot detect hidden state passed to a network.
