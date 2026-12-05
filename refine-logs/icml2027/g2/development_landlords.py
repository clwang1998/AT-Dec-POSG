"""Versioned, deterministic candidate landlords for generated development only.

The weak rule mirrors the G1 pass-first policy. The shedding rule is a new
candidate, not an established strong opponent: use a preregistered screen
against fixed external farmer heuristics before choosing it for an experiment.
Freeze the chosen policy/version before looking at outcome differences of the
study arms. This module does not use an engine, learned weights, or private
farmer hands. An unseen-rank pool is derived from deck minus legal information.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache


SCHEMA = "fixed-role-landlord-legal-view-v1"
WEAK = "weak-pass-first-v1"
SHEDDING = "public-shedding-v1"
POLICIES = (WEAK, SHEDDING)
TURN = ("landlord", "landlord_down", "landlord_up")
RANKS = (*range(3, 15), 17, 20, 30)
RANK_INDEX = {rank: i for i, rank in enumerate(RANKS)}
CAPACITIES = (4,) * 13 + (1, 1)
START = (20, 17, 17)
RANK_STRAIGHT_LIMIT = 12  # 3 through ace; not two or jokers
MAX_PUBLIC_STEPS = 180
PUBLIC_FIELDS = ("player_position", "player_hand_cards", "three_landlord_cards",
                 "played_cards", "card_play_action_seq", "legal_actions")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _counts(cards):
    counts = [0] * len(RANKS)
    for card in cards:
        counts[RANK_INDEX[card]] += 1
    return tuple(counts)


def _cards(cards):
    _require(isinstance(cards, (tuple, list)) and len(cards) <= 54, "invalid rank list")
    _require(all(type(c) is int and c in RANK_INDEX for c in cards), "invalid card rank")
    result = tuple(sorted(cards))
    _require(all(n <= available for n, available in zip(_counts(result), CAPACITIES)), "rank exceeds deck")
    return result


@dataclass(frozen=True)
class LandlordView:
    own: tuple[int, ...]
    bottom: tuple[int, ...]
    played: tuple[tuple[int, ...], ...]  # TURN order
    history: tuple[tuple[str, tuple[int, ...]], ...]
    candidates: tuple[tuple[int, ...], ...]

    @property
    def remaining(self):
        return tuple(n - len(cards) for n, cards in zip(START, self.played))

    @property
    def unseen(self):
        used = _counts((*self.own, *(card for cards in self.played for card in cards)))
        return tuple(cap - seen for cap, seen in zip(CAPACITIES, used))


def view_from_infoset(info):
    """Project a native landlord observation; optionally pass an allowlist proxy."""
    seat, own, bottom, played, history, choices = (getattr(info, name) for name in PUBLIC_FIELDS)
    _require(seat == TURN[0], "only the currently acting landlord may enter this projection")
    _require(isinstance(played, dict) and set(played) == set(TURN), "invalid public played-card ledger")
    _require(isinstance(history, (tuple, list)) and len(history) < MAX_PUBLIC_STEPS, "invalid public history")
    _require(isinstance(choices, (tuple, list)) and bool(choices), "missing referee legal actions")
    events = []
    for event in history:
        _require(isinstance(event, (tuple, list)) and len(event) == 2, "malformed public event")
        events.append((event[0], _cards(event[1])))
    return LandlordView(own=_cards(own), bottom=_cards(bottom),
                        played=tuple(_cards(played[s]) for s in TURN), history=tuple(events),
                        candidates=tuple(sorted({_cards(action) for action in choices})))


def _validate(view):
    _require(type(view) is LandlordView and type(view.played) is tuple and len(view.played) == 3
             and type(view.candidates) is tuple and view.candidates and type(view.history) is tuple
             and len(view.history) < MAX_PUBLIC_STEPS and len(view.history) % 3 == 0,
             "expected a live immutable landlord decision")
    fields = (view.own, view.bottom, *view.played, *view.candidates)
    _require(all(type(cards) is tuple and _cards(cards) == cards for cards in fields), "noncanonical rank tuple")
    _require(tuple(sorted(set(view.candidates))) == view.candidates, "noncanonical referee candidates")
    hand = Counter(view.own)
    _require(all(Counter(a) <= hand for a in view.candidates), "candidate includes a card outside the landlord hand")
    _require(len(view.bottom) <= 3 and Counter(view.bottom) <= hand, "public bottom is not in the landlord hand")
    _require(len(view.own) == view.remaining[0] and min(view.remaining) > 0 and min(view.unseen) >= 0,
             "inconsistent public live-game card accounting")
    used = {seat: Counter() for seat in TURN}
    for i, event in enumerate(view.history):
        _require(type(event) is tuple and len(event) == 2, "noncanonical public event")
        seat, cards = event
        _require(seat == TURN[i % 3] and type(cards) is tuple and _cards(cards) == cards,
                 "public history disagrees with fixed-role turn order or card format")
        used[seat].update(cards)
    _require(all(used[s] == Counter(p) for s, p in zip(TURN, view.played)),
             "public event history disagrees with the played-card ledger")
    _require((() in view.candidates) == any(a for _, a in view.history[-2:]),
             "referee pass availability disagrees with the previous two moves")


def _serial_segments(hand, copies, minimum):
    start = 0
    while start < RANK_STRAIGHT_LIMIT:
        if hand[start] < copies:
            start += 1
            continue
        end = start + 1
        while end < RANK_STRAIGHT_LIMIT and hand[end] >= copies:
            end += 1
        if end-start >= minimum:
            yield start, end
        start = end


def _rank_groups(hand):
    # Each nonempty rank is one group (including four-of-a-kind). Bundle
    # single/pair rank groups onto triples and optionally keep the joker bomb.
    ordinary = sum(n > 0 for n in hand)
    triple = sum(n == 3 for n in hand)
    singles_or_pairs = sum(n in (1, 2) for n in hand)
    preserve_jokers = min(hand[-2:])
    return min(ordinary - min(triple, singles_or_pairs),
               ordinary - preserve_jokers - min(triple, singles_or_pairs-2*preserve_jokers))


@lru_cache(maxsize=4096)
def _estimate_groups(hand):
    # Bound work by three fixed extraction orders, no hidden allocation or
    # combinatorial search. Each greedy pass extracts a maximal contiguous
    # run; the rank grouping that remains is a cheap estimate, not exact DP.
    schedules = (((3, 2), (2, 3), (1, 5)), ((2, 3), (1, 5), (3, 2)),
                 ((1, 5), (3, 2), (2, 3)))
    best = _rank_groups(hand)
    for order in schedules:
        left, groups = list(hand), 0
        for copies, minimum in order:
            while True:
                runs = tuple(_serial_segments(left, copies, minimum))
                if not runs:
                    break
                start, end = max(runs, key=lambda xy: (xy[1]-xy[0], -xy[0]))
                for k in range(start, end):
                    left[k] -= copies
                groups += 1
        best = min(best, groups + _rank_groups(left))
    return best


def _pattern(move):
    # Only recognizing a conservative family is enough for safe lead/control
    # bounds. Complex attachments go through the explicitly unclassified path.
    if move == (20, 30):
        return "rocket", 0, 0, 2
    groups = sorted(Counter(move).items())
    if len(groups) == 1:
        rank, n = groups[0]
        return "bomb" if n == 4 else "equal", RANK_INDEX[rank], n, 1
    start, copies = groups[0]
    span = len(groups)
    if copies in (1, 2, 3) and span >= {1: 5, 2: 3, 3: 2}[copies] and all(
        rank == start+i and n == copies and rank <= 14 for i, (rank, n) in enumerate(groups)
    ):
        return "serial", RANK_INDEX[start], copies, span
    return "other", 0, 0, 0


def _can_beat(move, unseen, capacity):
    """Conservative reply envelope from the pooled public upper bounds.

    True need not mean one farmer actually holds the counter, let alone will
    play it; False for a recognized move rules out a larger same-shape move
    and any allowed bomb of the necessary size.
    """
    family, rank, copies, span = _pattern(move)
    if family == "rocket":
        return False
    if capacity >= 2 and unseen[-2] and unseen[-1]:
        return True
    if capacity >= 4 and any(unseen[i] == 4 for i in range(rank+1 if family == "bomb" else 0, 13)):
        return True
    if family == "bomb" or capacity < len(move):
        return False
    if family == "equal":
        return any(n >= copies for n in unseen[rank+1:])
    if family == "serial":
        return any(all(unseen[i+j] >= copies for j in range(span))
                   for i in range(rank+1, RANK_STRAIGHT_LIMIT-span+1))
    return True


def _shedding(view):
    hand, unseen = _counts(view.own), view.unseen
    farmer_sizes = view.remaining[1:]
    threatened = min(farmer_sizes)
    response = () in view.candidates
    # When either farmer is near empty, keeping public control earns a larger
    # premium. No assumption about who has any particular unseen rank.
    base_groups = _estimate_groups(hand)
    last = next((move for _, move in reversed(view.history[-2:]) if move), None) if response else None
    options = []
    for move in view.candidates:
        if move == view.own:
            return move  # referee-listed immediate out, even if a bomb
        if not move:
            pass_score = -16 if threatened == 1 else -8 if threatened == 2 else 0
            if last and not _can_beat(last, unseen, max(farmer_sizes)):
                pass_score -= 3  # depriving a farmer of the lead can be valuable
            options.append((pass_score, 0, 0, move))
            continue
        used = _counts(move)
        after = tuple(n-v for n, v in zip(hand, used))
        groups = _estimate_groups(after)
        control = not _can_beat(move, unseen, max(farmer_sizes))
        family, rank, _, _ = _pattern(move)
        if control and groups == 1:
            # Two-turn out under the pooled conservative reply check and a
            # single recognized residual combination, not a hindsight search.
            residual = tuple(r for r, n in zip(RANKS, after) for _ in range(n))
            if _pattern(residual)[0] != "other":
                options.append((10_000, -len(move), rank, move))
                continue
        score = 16*(base_groups-groups) + 2*len(move)
        if control:
            score += 9 + (13 if threatened <= 2 else 0)
        if family in ("bomb", "rocket"):
            score -= 24 if threatened > 3 else 7
        else:
            score -= 8*sum(n == 4 and v > 0 for n, v in zip(hand, used))
            score -= 7*(hand[-2:] == (1, 1) and bool(used[-2] or used[-1]))
        # Spend high ranks sparingly, except a single when a farmer may go out
        # on their very next card. A lead of multiple cards also blocks that out.
        score -= sum(n*max(0, i-8) for i, n in enumerate(used))
        if threatened == 1:
            score += 10 if len(move) > 1 else 2*rank - 15
        elif threatened == 2 and len(move) > 2:
            score += 7
        options.append((score, -len(move), rank, move))
    # Prefer highest score, then more cards shed, lower main rank, and finally
    # lexicographic action. Never synthesize or substitute a generated move.
    return min(options, key=lambda row: (-row[0], row[1], row[2], row[3]))[-1]


def choose_landlord(policy: str, view: LandlordView) -> tuple[int, ...]:
    """Select one referee-listed action from a typed, validated legal packet."""
    _require(type(policy) is str and policy in POLICIES, "unknown versioned landlord policy")
    _validate(view)
    if policy == WEAK:
        return min(view.candidates, key=lambda a: (len(a), a))
    return _shedding(view)


def landlord_action(policy: str, info) -> tuple[int, ...]:
    return choose_landlord(policy, view_from_infoset(info))
