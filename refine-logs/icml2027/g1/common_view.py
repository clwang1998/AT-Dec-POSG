"""G1-v1: lossless legal actor views for fixed-role Doudizhu."""
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json

import numpy as np

SCHEMA = "g1-common32-v1"
WINDOW = 32
SEATS = ("landlord", "landlord_up", "landlord_down")
TURN = ("landlord", "landlord_down", "landlord_up")
RANKS = tuple(range(3, 15)) + (17, 20, 30)
DECK = Counter({r: 4 if r < 20 else 1 for r in RANKS})
START = (20, 17, 17)
SIZE = 54
H_SNAPSHOT = 6 * SIZE + 3 + 2
H_DIM = H_SNAPSHOT + WINDOW * 58


@dataclass(frozen=True)
class Event:
    seat: str
    # () is a genuine pass; None is an occupied event with erased payload.
    cards: tuple | None


@dataclass(frozen=True)
class CommonView:
    seat: str
    own: tuple
    bottom: tuple
    played: tuple
    candidates: tuple
    # Always chronological, left padded by None. No timestamp or game ID.
    trace: tuple

    @property
    def unseen(self):
        remainder = DECK.copy()
        remainder.subtract(self.own)
        for hand in self.played:
            remainder.subtract(hand)
        if min(remainder.values()) < 0:
            raise ValueError("card accounting exceeds one deck")
        return tuple(sorted(remainder.elements()))

    @property
    def remaining(self):
        return tuple(n - len(used) for n, used in zip(START, self.played))


@dataclass(frozen=True)
class Packed:
    h: np.ndarray
    candidates: np.ndarray
    dmc_z: np.ndarray
    dmc_x: np.ndarray


def _cards(cards):
    result = []
    for card in cards:
        if isinstance(card, (bool, np.bool_)) or not isinstance(card, (int, np.integer)):
            raise ValueError("card identifiers must be integers")
        result.append(int(card))
    result = tuple(sorted(result))
    if not Counter(result) <= DECK:
        raise ValueError("invalid card multiset")
    return result


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sender(receiver, lag):
    return TURN[(TURN.index(receiver) - lag) % len(TURN)]


def _validate(view):
    _require(view.seat in SEATS[1:], "fixed-role farmer only")
    _require(len(view.played) == 3 and len(view.trace) == WINDOW, "wrong record dimensions")
    for cards in (view.own, view.bottom, *view.played, *view.candidates):
        _require(_cards(cards) == cards, "noncanonical cards")
    _require(view.candidates == tuple(sorted(set(view.candidates))) and len(view.candidates) > 0,
             "empty, duplicate or noncanonical legal candidate list")
    _require(all(Counter(c) <= Counter(view.own) for c in view.candidates),
             "candidate contains a card outside the actor's hand")
    _require(all(0 < n <= m for n, m in zip(view.remaining, START)) and
             len(view.own) == view.remaining[SEATS.index(view.seat)], "inconsistent hand sizes")
    _require(len(view.bottom) <= 3 and Counter(view.bottom) <= Counter(view.unseen),
             "public remaining bottom cards must be from the unseen pool")
    observed_events = False
    visible_plays = {seat: Counter() for seat in SEATS}
    for i, event in enumerate(view.trace):
        if event is None:
            _require(not observed_events, "padding must precede occupied slots")
            continue
        observed_events = True
        _require(isinstance(event, Event) and event.seat == _sender(view.seat, WINDOW - i),
                 "history disagrees with public fixed-role turn order")
        if event.cards is not None:
            _require(_cards(event.cards) == event.cards, "bad public action payload")
            visible_plays[event.seat].update(event.cards)
    _require(all(visible_plays[s] <= Counter(played) for s, played in zip(SEATS, view.played)),
             "visible suffix disagrees with the public cumulative card ledger")
    return view


def capture(info):
    """Project only allowed fields from a real game's farmer decision."""
    seat = info.player_position
    history = info.card_play_action_seq[-WINDOW:]
    events = tuple(Event(who, _cards(cards)) for who, cards in history)
    return _validate(CommonView(
        seat=seat, own=_cards(info.player_hand_cards), bottom=_cards(info.three_landlord_cards),
        played=tuple(_cards(info.played_cards[s]) for s in SEATS),
        candidates=tuple(sorted({_cards(c) for c in info.legal_actions})),
        trace=(None,) * (WINDOW - len(events)) + events,
    ))


def ablate(view, fraction, *, deal_seed, next_step, mask_seed=0):
    """Remove only selected teammate payloads before tensorization; never advance RNG."""
    _validate(view)
    _require(0 <= fraction <= 1, "erasure fraction outside [0, 1]")
    if fraction == 0:
        return view
    numerator, denominator = float(fraction).as_integer_ratio()
    threshold = (numerator << 256) // denominator
    _require(isinstance(next_step, (int, np.integer)) and
             next_step >= sum(event is not None for event in view.trace), "invalid absolute event index")
    teammate = SEATS[2] if view.seat == SEATS[1] else SEATS[1]
    out = list(view.trace)
    for i, event in enumerate(out):
        if event is None or event.seat != teammate or event.cards is None:
            continue
        absolute = next_step - WINDOW + i
        key = f"{SCHEMA}|{mask_seed}|{deal_seed}|{view.seat}|{absolute}".encode("ascii")
        if int.from_bytes(hashlib.sha256(key).digest(), "big") < threshold:
            out[i] = Event(event.seat, None)
    return replace(view, trace=tuple(out))


def _bits(cards):
    count = Counter(cards)
    return [int(i < count[r]) for r in RANKS for i in range(DECK[r])]


def _from_bits(bits):
    cards = []
    i = 0
    for rank in RANKS:
        width = DECK[rank]
        chunk = bits[i:i+width].tolist()
        n = int(sum(chunk))
        _require(chunk == [1]*n + [0]*(width-n), "bad card thermometer")
        cards += [rank]*n
        i += width
    return tuple(cards)


def _one_hot(values, labels, message):
    seq = values.tolist()
    _require(seq.count(1) == 1 and seq.count(0) == len(seq)-1, message)
    return labels[seq.index(1)]


def pack(view):
    """Two injective encodings of exactly the same record."""
    _validate(view)
    snap = [_bits(x) for x in (view.own, view.unseen, view.bottom, *view.played)]
    seat = [int(view.seat == who) for who in SEATS[1:]]
    h = np.zeros(H_DIM, dtype=np.float32)
    h[:H_SNAPSHOT] = [x for row in snap for x in row] + [
        n / cap for n, cap in zip(view.remaining, START)
    ] + seat
    hist_h = h[H_SNAPSHOT:].reshape(WINDOW, 58)
    for i, event in enumerate(view.trace):
        if event is not None:
            hist_h[i, SEATS.index(event.seat)] = 1
            if event.cards is None:
                hist_h[i, 3] = 1
            else:
                hist_h[i, 4:] = _bits(event.cards)
    count_bits = [int(i == n) for n, cap in zip(view.remaining, START)
                  for i in range(1, cap + 1)]
    candidates = np.asarray([_bits(cards) for cards in view.candidates], dtype=np.float32)
    z = np.empty((len(candidates), 40, SIZE), dtype=np.float32)
    z[:, 0, :] = candidates
    z[:, 1:8, :] = [count_bits] + snap
    occupied = [event for event in view.trace if event is not None]
    rows = [[-1]*SIZE] * (WINDOW-len(occupied))
    rows += [[-2]*SIZE if e.cards is None else _bits(e.cards) for e in reversed(occupied)]
    z[:, 8:, :] = rows
    x = np.zeros((len(candidates), 15), dtype=np.float32)
    x[:, :2] = seat
    for a in (h, candidates, z, x):
        a.setflags(write=False)
    return Packed(h, candidates, z, x)


def recover_h(packed):
    h = packed.h
    _require(h.shape == (H_DIM,), "wrong H dimensions")
    own, unseen, bottom, *played = tuple(
        _from_bits(b) for b in h[:6*SIZE].reshape(6, SIZE)
    )
    seat = _one_hot(h[6*SIZE+3:H_SNAPSHOT], SEATS[1:], "bad H seat")
    trace = []
    for b in h[H_SNAPSHOT:].reshape(WINDOW, 58):
        if not b.any():
            trace.append(None)
        else:
            s = _one_hot(b[:3], SEATS, "bad H sender")
            _require(b[3] in (0, 1), "bad erasure bit")
            _require(b[3] == 0 or not b[4:].any(), "erased payload was retained")
            trace.append(Event(s, None if b[3] else _from_bits(b[4:])))
    view = _validate(CommonView(seat, own, bottom, tuple(played),
                               tuple(_from_bits(b) for b in packed.candidates), tuple(trace)))
    _require(unseen == view.unseen and np.array_equal(
        h[6*SIZE:6*SIZE+3], np.asarray([n/m for n, m in zip(view.remaining, START)], dtype=np.float32)
    ), "H redundant counts disagree")
    return view


def recover_dmc(packed):
    x, z = packed.dmc_x, packed.dmc_z
    _require(z.ndim == 3 and z.shape[1:] == (40, SIZE) and len(z) > 0 and
             x.shape == (len(z), 15), "wrong DMC dimensions")
    _require(np.all(x == x[0]) and not x[0, 2:].any() and
             np.all(z[:, 1:] == z[0, 1:]), "DMC per-candidate extras")
    seat = _one_hot(x[0, :2], SEATS[1:], "bad DMC seat")
    own, unseen, bottom, *played = tuple(_from_bits(b) for b in z[0, 2:8])
    trace = []
    occupied = []
    for b in z[0, 8:]:
        if np.all(b == -1):
            _require(not occupied, "DMC padding appeared after history")
            trace.append(None)
        else:
            occupied.append(None if np.all(b == -2) else _from_bits(b))
    for i, cards in enumerate(reversed(occupied), start=len(trace)):
        trace.append(Event(_sender(seat, WINDOW-i), cards))
    view = _validate(CommonView(seat, own, bottom, tuple(played),
                               tuple(_from_bits(b) for b in z[:, 0]), tuple(trace)))
    counts = tuple(_one_hot(p, list(range(1, m+1)), "bad DMC count") for m, p in
                   zip(START, np.split(z[0, 1], np.cumsum(START)[:-1])))
    _require(unseen == view.unseen and counts == view.remaining, "DMC redundant counts disagree")
    return view


def fingerprint(view):
    _validate(view)
    value = [SCHEMA, view.seat, view.own, view.bottom, view.played, view.candidates,
             [None if e is None else [e.seat, e.cards] for e in view.trace]]
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode("utf-8")).hexdigest()
