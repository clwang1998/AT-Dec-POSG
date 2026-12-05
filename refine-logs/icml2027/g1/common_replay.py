"""Versioned, one-capture sampling and replay boundary for common32 fixed-role play."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np

import common_view as cv

SCHEMA = cv.SCHEMA
CRITIC_DIM = 108
TEAM = cv.SEATS[1:]


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _frozen(a):
    # bytes backing makes these arrays immutable even via setflags(write=True).
    a = np.ascontiguousarray(a, dtype="<f4")
    return np.frombuffer(a.tobytes(), dtype="<f4").reshape(a.shape)


def _add_array(digest, a):
    a = np.ascontiguousarray(a)
    digest.update(str((a.shape, a.dtype.str)).encode("ascii") + b"\0")
    digest.update(a.tobytes())


def _decision_digest(view, packed):
    h = sha256(cv.fingerprint(view).encode("ascii") + b"\0")
    for a in (packed.h, packed.candidates, packed.dmc_z, packed.dmc_x):
        _add_array(h, a)
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class Decision:
    view: cv.CommonView
    packed: cv.Packed
    schema: str
    digest: str


def capture_decision(infoset, *, fraction=0, deal_seed=0, next_step=0, mask_seed=0):
    view = cv.ablate(cv.capture(infoset), fraction, deal_seed=deal_seed,
                     next_step=next_step, mask_seed=mask_seed)
    packed = cv.pack(view)
    packed = cv.Packed(*(_frozen(a) for a in
                         (packed.h, packed.candidates, packed.dmc_z, packed.dmc_x)))
    return Decision(view, packed, SCHEMA, _decision_digest(view, packed))


def verify_decision(frame):
    _check(type(frame) is Decision and frame.schema == SCHEMA, "missing or wrong observation schema")
    p = frame.packed
    n = len(frame.view.candidates)
    for a, shape in [(p.h, (cv.H_DIM,)), (p.candidates, (n, 54)),
                     (p.dmc_z, (n, 40, 54)), (p.dmc_x, (n, 15))]:
        _check(isinstance(a, np.ndarray) and a.shape == shape and
               a.dtype == np.dtype("<f4") and not a.flags.writeable and np.all(np.isfinite(a)),
               "invalid captured observation array")
    _check(frame.digest == _decision_digest(frame.view, p), "actor decision digest changed")
    _check(cv.recover_h(p) == frame.view and cv.recover_dmc(p) == frame.view,
           "actor packet does not recover the common record")
    return frame


def action_for(frame, index):
    _check(type(index) is int and 0 <= index < len(frame.view.candidates),
           "candidate index outside actor's legal catalog")
    return frame.view.candidates[index]


def deploy_action(agent, frame):
    verify_decision(frame)
    score = np.asarray(agent.score(frame))
    _check(score.shape == (len(frame.view.candidates),) and np.isfinite(score).all(),
           "invalid deployed scores")
    return action_for(frame, int(score.argmax()))


def critic_features(infoset):
    """Training-only CTDE context, never serialized into an actor Decision."""
    hands = infoset.all_handcards
    return _frozen(np.asarray([bit for p in TEAM for bit in
                               cv._bits(cv._cards(hands[p]))], dtype=np.float32))


@dataclass(frozen=True, eq=False)
class HRow:
    frame: Decision
    next_frame: Decision | None
    index: int
    reward: float
    terminal: bool
    label: tuple | None
    critic: np.ndarray
    next_critic: np.ndarray | None
    schema: str


def verify_h_row(row):
    _check(type(row) is HRow and row.schema == SCHEMA, "legacy or wrong H replay schema")
    verify_decision(row.frame)
    action_for(row.frame, row.index)
    _check(type(row.terminal) is bool and row.terminal == (row.next_frame is None) ==
           (row.next_critic is None), "inconsistent terminal/next decision")
    _check(isfinite(row.reward), "nonfinite reward")
    if row.next_frame is not None:
        verify_decision(row.next_frame)
    for a in (row.critic,) if row.terminal else (row.critic, row.next_critic):
        _check(isinstance(a, np.ndarray) and a.shape == (CRITIC_DIM,) and
               a.dtype == np.dtype("<f4") and not a.flags.writeable and np.isfinite(a).all(),
               "invalid training-only critic context")
    if row.label is not None:
        _check(type(row.label) is tuple and len(row.label) == len(cv.RANKS) and
               all(type(n) is int and 0 <= n <= cv.DECK[r] for r, n in zip(cv.RANKS, row.label)),
               "invalid supervised private rank counts")
    return row


def make_h_row(frame, index, *, reward, next_frame, critic, next_critic, label=None):
    return verify_h_row(HRow(frame, next_frame, index, float(reward), next_frame is None,
                             None if label is None else tuple(int(x) for x in label),
                             _frozen(critic), None if next_critic is None else _frozen(next_critic), SCHEMA))


@dataclass(frozen=True, eq=False)
class DmcRow:
    frame: Decision
    index: int
    z: np.ndarray
    x: np.ndarray
    utility: float
    labels: object
    schema: str
    selected_input_sha256: str


def _row_digest(frame, index, z, x):
    h = sha256(f"{SCHEMA}|{frame.digest}|{index}".encode("ascii") + b"\0")
    _add_array(h, z)
    _add_array(h, x)
    return h.hexdigest()


def verify_dmc_row(row):
    _check(type(row) is DmcRow and row.schema == SCHEMA, "legacy or wrong DMC replay schema")
    verify_decision(row.frame)
    action_for(row.frame, row.index)
    _check(isfinite(row.utility), "nonfinite MC utility")
    p = row.frame.packed
    for actual, expected in ((row.z, p.dmc_z[row.index]), (row.x, p.dmc_x[row.index])):
        _check(isinstance(actual, np.ndarray) and actual.shape == expected.shape and
               actual.dtype == expected.dtype and not actual.flags.writeable and
               np.array_equal(actual, expected),
               "DMC learner row differs from exact deployed actor input (legacy same-shape input?)")
    _check(row.selected_input_sha256 == _row_digest(row.frame, row.index, row.z, row.x),
           "DMC actor/learner selected input digest changed")
    return row


def make_dmc_row(frame, index, *, utility, labels):
    action_for(frame, index)
    z, x = (_frozen(a[index]) for a in (frame.packed.dmc_z, frame.packed.dmc_x))
    return verify_dmc_row(DmcRow(frame, index, z, x, float(utility), labels, SCHEMA,
                                 _row_digest(frame, index, z, x)))
