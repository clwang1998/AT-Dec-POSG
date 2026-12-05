"""Research-only F/M landlord observation; no policy, learner or simulator.

The referee captures the legal state once. F and M can receive only a
``LandlordObservationV1`` (or its corresponding pack), never the referee
frame. M drops the specified farmer action payloads in the last 32 events.
It retains legal candidates and all shared snapshot values, so this is not
total information erasure. This interface does not change any existing agent.
"""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np

from development_landlords import (CAPACITIES, RANKS, START, TURN, _cards,
                                   _validate as _validate_referee, view_from_infoset)


SCHEMA = "e3-fixed-role-landlord-observation-v1"
WINDOW = 32
CARDS = sum(CAPACITIES)
SNAPSHOT_DIM = 6 * CARDS + 3
HISTORY_DIM = 4 + CARDS


def _need(ok, message):
    if not bool(ok):
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class LandlordEvent:
    sender: str
    cards: tuple[int, ...] | None  # () is a real pass; None is an erased event.


@dataclass(frozen=True, slots=True)
class LandlordObservationV1:
    own: tuple[int, ...]
    bottom: tuple[int, ...]
    played: tuple[tuple[int, ...], ...]  # TURN order, all cumulative public played cards.
    trace: tuple[LandlordEvent | None, ...]  # None slot is left padding; own recent actions intact.
    candidates: tuple[tuple[int, ...], ...]  # canonical order of the actual referee catalog.

    @property
    def remaining(self):
        return tuple(n - len(used) for n, used in zip(START, self.played))

    @property
    def unseen(self):
        counts = Counter(dict(zip(RANKS, CAPACITIES)))
        counts.subtract(self.own)
        for cards in self.played:
            counts.subtract(cards)
        _need(min(counts.values()) >= 0, "public card accounting exceeds deck")
        return tuple(sorted(counts.elements()))


@dataclass(frozen=True, slots=True)
class RefereeFrame:
    """Keep at referee; do not pass to any F/M model or opponent callback."""
    _intact: LandlordObservationV1


@dataclass(frozen=True, slots=True)
class PackedLandlordObservation:
    snapshot: np.ndarray
    history: np.ndarray
    candidates: np.ndarray


def _validate(obs):
    _need(type(obs) is LandlordObservationV1 and type(obs.played) is tuple and len(obs.played) == len(TURN)
          and type(obs.trace) is tuple and len(obs.trace) == WINDOW and type(obs.candidates) is tuple
          and len(obs.candidates) > 0, "expected immutable landlord observation-v1")
    for cards in (obs.own, obs.bottom, *obs.played, *obs.candidates):
        _need(type(cards) is tuple and _cards(cards) == cards, "invalid canonical rank payload")
    _need(obs.candidates == tuple(sorted(set(obs.candidates))), "candidate catalog is not canonical")
    hand = Counter(obs.own)
    _need(all(Counter(a) <= hand for a in obs.candidates) and len(obs.bottom) <= 3
          and Counter(obs.bottom) <= hand and min(obs.remaining) > 0 and len(obs.own) == obs.remaining[0],
          "invalid actual landlord snapshot or action catalog")
    obs.unseen  # independently enforces deck accounting without private hands.
    seen_occupied = False
    visible = {s: Counter() for s in TURN}
    for i, entry in enumerate(obs.trace):
        if entry is None:
            _need(not seen_occupied, "padding must precede observations")
            continue
        seen_occupied = True
        _need(type(entry) is LandlordEvent and entry.sender == TURN[(i-WINDOW) % len(TURN)],
              "wrong sender for relative turn slot")
        if entry.cards is None:
            _need(entry.sender != TURN[0], "must never erase landlord event")
        else:
            _need(type(entry.cards) is tuple and _cards(entry.cards) == entry.cards, "invalid event rank payload")
            visible[entry.sender].update(entry.cards)
    _need(all(visible[s] <= Counter(p) for s, p in zip(TURN, obs.played)),
          "visible history disagrees with public cumulative ledger")
    return obs


def capture_referee(legal_infoset):
    """Capture only six whitelisted fields using the existing legal projector.

    ``view_from_infoset`` copies the lawful full history for validation inside
    this boundary. Neither the source nor the discarded prefix is returned.
    A masker must start from this clean frame, not a second simulator read.
    """
    view = view_from_infoset(legal_infoset)
    _validate_referee(view)
    history = tuple(LandlordEvent(sender, cards) for sender, cards in view.history[-WINDOW:])
    trace = (None,)*(WINDOW-len(history)) + history
    return RefereeFrame(_validate(LandlordObservationV1(view.own, view.bottom, view.played, trace, view.candidates)))


def _selected(obs, targets):
    available = tuple(i for i, e in enumerate(obs.trace) if e is not None and e.sender != TURN[0])
    if targets is None:
        return available
    _need(type(targets) is tuple and all(type(i) is int and i in available for i in targets)
          and targets == tuple(sorted(set(targets))), "targets must be sorted unique occupied farmer slots")
    return targets


def project(frame, *, fraction, targets=None):
    """Referee-only endpoint routing. Neither fraction nor targets enter the actor packet.

    ``fraction=0`` is F and the M zero-mask control. ``fraction=1`` erases all
    requested slots (default: every recent farmer event, including passes).
    Intermediate rates are intentionally not implemented; a later registered
    selection rule may pass a target tuple without changing the actor API.
    """
    _need(type(frame) is RefereeFrame and type(fraction) in (int, float) and fraction in (0, 1),
          "expected referee frame and endpoint fraction 0 or 1")
    obs = _validate(frame._intact)
    _need(all(e is None or e.cards is not None for e in obs.trace), "referee observation must be unmasked")
    chosen = _selected(obs, targets)
    if fraction == 0 or not chosen:
        return obs
    trace = list(obs.trace)
    for i in chosen:
        trace[i] = LandlordEvent(trace[i].sender, None)
    return _validate(replace(obs, trace=tuple(trace)))


def _bits(cards):
    counts = Counter(cards)
    return tuple(int(j < counts[rank]) for rank, capacity in zip(RANKS, CAPACITIES) for j in range(capacity))


def _freeze(array):
    result = np.ascontiguousarray(array, dtype="<f4")
    return np.frombuffer(result.tobytes(), dtype="<f4").reshape(result.shape)


def pack(obs):
    obs = _validate(obs)
    snapshot = [bit for cards in (obs.own, obs.bottom, *obs.played, obs.unseen) for bit in _bits(cards)]
    snapshot.extend(obs.remaining)
    h = np.zeros((WINDOW, HISTORY_DIM), dtype="<f4")
    for i, event in enumerate(obs.trace):
        if event is not None:
            h[i, TURN.index(event.sender)] = 1
            if event.cards is None:
                h[i, 3] = 1
            else:
                h[i, 4:] = _bits(event.cards)
    return PackedLandlordObservation(_freeze(snapshot), _freeze(h), _freeze([_bits(c) for c in obs.candidates]))


def choose_action(obs, index):
    """Map policy index into the unchanged referee-supplied legal catalog."""
    _validate(obs)
    _need(type(index) is int and 0 <= index < len(obs.candidates), "index outside captured referee catalog")
    return obs.candidates[index]


def _same(a, b):
    return a.dtype.str == b.dtype.str and a.shape == b.shape and a.tobytes() == b.tobytes()


def pack_sha256(packed):
    digest = sha256(SCHEMA.encode("ascii")+b"\0")
    for array in (packed.snapshot, packed.history, packed.candidates):
        digest.update(json.dumps([array.dtype.str, array.shape], separators=(",", ":")).encode("ascii")+b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def audit_projection(frame, *, targets=None):
    """Assert exact F/M zero-mask identity and full-mask field/byte confinement."""
    f = project(frame, fraction=0)
    m0 = project(frame, fraction=0, targets=targets)
    m1 = project(frame, fraction=1, targets=targets)
    a, b, c = (pack(obs) for obs in (f, m0, m1))
    _need(f == m0 and all(_same(x, y) for x, y in ((a.snapshot, b.snapshot), (a.history, b.history),
                                                   (a.candidates, b.candidates))), "p=0 changed F bytes")
    _need((f.own, f.bottom, f.played, f.candidates, f.unseen, f.remaining) ==
          (m1.own, m1.bottom, m1.played, m1.candidates, m1.unseen, m1.remaining)
          and _same(a.snapshot, c.snapshot) and _same(a.candidates, c.candidates), "mask altered fixed common arrays")
    selected = _selected(f, targets)
    for i, event in enumerate(f.trace):
        _need(_same(a.history[i, :3], c.history[i, :3]), "sender or padding changed")
        if i in selected:
            _need(m1.trace[i] == LandlordEvent(event.sender, None) and a.history[i, 3] == 0
                  and c.history[i, 3] == 1 and not c.history[i, 4:].any(), "target not erased in typed/packed record")
        else:
            _need(event == m1.trace[i] and _same(a.history[i], c.history[i]), "changed an untargeted event")
    return {"schema": SCHEMA, "intact_sha256": pack_sha256(a), "zero_sha256": pack_sha256(b),
            "masked_sha256": pack_sha256(c), "erased_slots": len(selected),
            "erased_real_passes": sum(f.trace[i].cards == () for i in selected),
            "untouched_padding": sum(event is None for event in f.trace)}
