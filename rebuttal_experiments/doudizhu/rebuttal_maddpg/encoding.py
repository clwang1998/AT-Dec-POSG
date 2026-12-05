"""Auditable actor encodings for the fixed-role Doudizhu experiment.

The actor view is deliberately built here instead of reusing the DMC
``GeneralModel`` observation wholesale.  That makes the legality boundary
auditable: the decentralized actor receives its own hand, quantities
derivable from its own hand and the public game record, and the dynamic legal
candidate set.  Variants L and H never read exact teammate cards.  Variant X
is the deliberately C4-violating upper bound and reads them in one isolated,
easy-to-audit branch.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import numpy as np


ACTION_DIM = 54
DEFAULT_HISTORY_LENGTH = 160
# A conservative fixed capacity above the engine's reported 154-action bound:
# at most 54 non-pass plays and at most two passes between successive plays.
PUBLIC_HISTORY_CAPACITY = 160
FARMER_POSITIONS = ("landlord_up", "landlord_down")
ACTOR_VARIANTS = ("L", "H", "X")
POSITION_TO_FARMER_INDEX = {
    "landlord_up": 0,
    "landlord_down": 1,
}
PUBLIC_POSITION_INDEX = {
    "landlord": 0,
    "landlord_up": 1,
    "landlord_down": 2,
}
HISTORY_EVENT_DIM = 3 + ACTION_DIM
TRACE_INTERVENTION_SCHEMA_VERSION = 1
TRACE_INTERVENTION_ALGORITHM = "sha256-counter-threshold-v1"
TRACE_INTERVENTION_SCOPE = "receiver_teammate_ordered_public_events_only"

ACTOR_INFORMATION_BOUNDARIES = {
    "L": "legal_local_snapshot_without_ordered_public_history",
    "H": "legal_local_snapshot_plus_ordered_public_history",
    "X": (
        "c4_explicit_latent_upper_bound_exact_teammate_remaining_hand_"
        "replaces_last_action_slot"
    ),
}

_CARD_TO_COLUMN = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
}


def cards_to_array(cards: Sequence[int]) -> np.ndarray:
    """Encode a card multiset with the same 54-bit layout used by DouZero."""

    result = np.zeros(ACTION_DIM, dtype=np.float32)
    counts: dict[int, int] = {}
    for raw_card in cards:
        card = int(raw_card)
        counts[card] = counts.get(card, 0) + 1
    for card, count in counts.items():
        if card < 20:
            column = _CARD_TO_COLUMN[card]
            for copy_index in range(min(count, 4)):
                result[column * 4 + copy_index] = 1.0
        elif card == 20:
            result[52] = 1.0
        elif card == 30:
            result[53] = 1.0
    return result


def actor_observation_dim(history_length: int) -> int:
    # own, aggregate unseen, public bottom cards, last action, three public
    # played-card multisets, three normalized hand sizes, bomb count, seat id.
    snapshot_dim = 7 * ACTION_DIM + 3 + 1 + 2
    return snapshot_dim + int(history_length) * HISTORY_EVENT_DIM


def teammate_position(receiver_position: str) -> str:
    """Return the other farmer seat without consulting private state."""

    receiver = str(receiver_position)
    if receiver == "landlord_up":
        return "landlord_down"
    if receiver == "landlord_down":
        return "landlord_up"
    raise ValueError(f"receiver must be a farmer, got {receiver!r}")


@dataclass(frozen=True)
class TraceInterventionSpec:
    """Counter-based teammate-event erasure specification.

    The decision for one eligible event is a pure SHA-256 threshold test.  It
    therefore consumes no Python, NumPy, or Torch RNG state, and using one seed
    makes every lower-probability mask a subset of every higher-probability
    mask on the same event universe.
    """

    probability: float = 0.0
    seed: int = 20_260_726

    def __post_init__(self) -> None:
        probability = float(self.probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("trace erasure probability must lie in [0, 1]")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("trace intervention seed must be an integer")
        object.__setattr__(self, "probability", probability)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": TRACE_INTERVENTION_SCHEMA_VERSION,
            "scope": TRACE_INTERVENTION_SCOPE,
            "algorithm": TRACE_INTERVENTION_ALGORITHM,
            "probability": self.probability,
            "seed": int(self.seed),
            "eligible_event": "event_position_equals_receiver_teammate",
            "replacement": "all_zero_history_event_vector",
            "preserves_receiver_own_events": True,
            "preserves_landlord_events": True,
            "nested_threshold_masks": True,
        }

    @property
    def sha256(self) -> str:
        canonical = json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def trace_event_identifier(
    *,
    intervention_seed: int,
    deal_seed: int,
    receiver_position: str,
    absolute_event_index: int,
) -> str:
    """Return the canonical counter key used for one event-mask decision."""

    receiver = str(receiver_position)
    teammate_position(receiver)
    return (
        f"{TRACE_INTERVENTION_ALGORITHM}|seed={int(intervention_seed)}|"
        f"deal={int(deal_seed)}|receiver={receiver}|"
        f"event={int(absolute_event_index)}"
    )


def should_erase_teammate_event(
    *,
    spec: TraceInterventionSpec,
    deal_seed: int,
    receiver_position: str,
    absolute_event_index: int,
) -> bool:
    """Pure nested-mask test; it intentionally does not call an RNG API."""

    if spec.probability <= 0.0:
        return False
    if spec.probability >= 1.0:
        return True
    identifier = trace_event_identifier(
        intervention_seed=spec.seed,
        deal_seed=deal_seed,
        receiver_position=receiver_position,
        absolute_event_index=absolute_event_index,
    )
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    counter = int.from_bytes(digest[:8], "big", signed=False)
    threshold = int(spec.probability * (1 << 64))
    return counter < threshold


def trace_mask_universe_summary(
    *,
    spec: TraceInterventionSpec,
    eval_seed_base: int,
    games: int,
    history_length: int,
) -> dict[str, object]:
    """Hash the fixed counter universe used to audit nested C4 masks.

    Actual game trajectories can diverge after an intervention.  This audit
    universe is deliberately trajectory-independent: every held-out deal,
    both possible farmer receivers, and every representable history index.
    A strict aggregator can therefore recompute all four masks and prove
    p=.1 is a subset of p=.3 without trusting aggregate exposure counts.
    """

    game_count = int(games)
    capacity = int(history_length)
    if game_count <= 0 or capacity <= 0:
        raise ValueError("mask audit universe requires positive games/capacity")
    universe_digest = hashlib.sha256()
    erased_digest = hashlib.sha256()
    erased_count = 0
    for game_index in range(game_count):
        deal_seed = int(eval_seed_base) + game_index
        for receiver in FARMER_POSITIONS:
            for event_index in range(capacity):
                identifier = trace_event_identifier(
                    intervention_seed=spec.seed,
                    deal_seed=deal_seed,
                    receiver_position=receiver,
                    absolute_event_index=event_index,
                )
                encoded = identifier.encode("utf-8") + b"\n"
                universe_digest.update(encoded)
                if should_erase_teammate_event(
                    spec=spec,
                    deal_seed=deal_seed,
                    receiver_position=receiver,
                    absolute_event_index=event_index,
                ):
                    erased_count += 1
                    erased_digest.update(encoded)
    eligible_count = game_count * len(FARMER_POSITIONS) * capacity
    return {
        "schema_version": 1,
        "domain": (
            "all_eval_deals_x_farmer_receivers_x_representable_event_indices"
        ),
        "eval_seed_base": int(eval_seed_base),
        "games": game_count,
        "history_length": capacity,
        "eligible_counters": eligible_count,
        "erased_counters": erased_count,
        "counter_universe_sha256": universe_digest.hexdigest(),
        "erased_counter_set_sha256": erased_digest.hexdigest(),
    }


@dataclass(frozen=True)
class PublicHistoryEncoding:
    values: np.ndarray
    raw_length: int
    truncated: bool
    eligible_teammate_events: int = 0
    erased_teammate_events: int = 0


def _public_history(
    infoset,
    history_length: int,
    *,
    deal_seed: int | None = None,
    intervention: TraceInterventionSpec | None = None,
) -> PublicHistoryEncoding:
    raw_events = list(getattr(infoset, "card_play_action_seq", ()))
    raw_length = len(raw_events)
    encoded = np.zeros(
        (int(history_length), HISTORY_EVENT_DIM),
        dtype=np.float32,
    )
    if history_length <= 0:
        return PublicHistoryEncoding(
            values=encoded.reshape(-1),
            raw_length=raw_length,
            truncated=raw_length > 0,
        )
    spec = intervention or TraceInterventionSpec()
    receiver = str(infoset.player_position)
    teammate = teammate_position(receiver)
    if spec.probability > 0.0 and deal_seed is None:
        raise ValueError(
            "deal_seed is required for non-intact trace intervention"
        )
    events = raw_events[-history_length:]
    offset = history_length - len(events)
    first_absolute_index = raw_length - len(events)
    eligible = 0
    erased = 0
    for local_index, event in enumerate(events):
        row = offset + local_index
        position, action = event
        event_position = str(position)
        position_index = PUBLIC_POSITION_INDEX[event_position]
        if event_position == teammate:
            eligible += 1
            if should_erase_teammate_event(
                spec=spec,
                deal_seed=0 if deal_seed is None else int(deal_seed),
                receiver_position=receiver,
                absolute_event_index=first_absolute_index + local_index,
            ):
                erased += 1
                continue
        encoded[row, position_index] = 1.0
        encoded[row, 3:] = cards_to_array(action)
    return PublicHistoryEncoding(
        values=encoded.reshape(-1),
        raw_length=raw_length,
        truncated=raw_length > history_length,
        eligible_teammate_events=eligible,
        erased_teammate_events=erased,
    )


def encode_local_state(
    infoset,
    *,
    variant: str,
    history_length: int,
    deal_seed: int | None = None,
    trace_intervention: TraceInterventionSpec | None = None,
    _history_encoding: PublicHistoryEncoding | None = None,
) -> np.ndarray:
    """Return an L/H legal view or the explicit-latent X upper bound."""

    position = str(infoset.player_position)
    if position not in POSITION_TO_FARMER_INDEX:
        raise ValueError(f"actor encoding is farmer-only, got {position!r}")
    normalized_variant = variant.upper()
    if normalized_variant not in ACTOR_VARIANTS:
        raise ValueError(
            f"variant must be one of {ACTOR_VARIANTS}, got {variant!r}"
        )

    own_hand = cards_to_array(infoset.player_hand_cards)

    # ``other_hand_cards`` is collapsed before use.  It is the aggregate
    # unobserved multiset (landlord + teammate), which can be derived from the
    # known deck, own hand, and public played cards.  The actor never receives
    # its partition into the two private hands.
    aggregate_unseen = cards_to_array(infoset.other_hand_cards)
    public_bottom = cards_to_array(infoset.three_landlord_cards)
    if normalized_variant == "X":
        # This is the *only* deployed-actor code path allowed to consult
        # all_handcards.  Reusing the existing 54-slot last-action block keeps
        # observation dimension and network parameter count exactly matched
        # to H.  The full ordered history still recovers the public last move.
        teammate = teammate_position(position)
        last_action = cards_to_array(infoset.all_handcards[teammate])
    else:
        last_action = cards_to_array(infoset.last_move)
    played = np.concatenate(
        [
            cards_to_array(infoset.played_cards[public_position])
            for public_position in ("landlord", "landlord_up", "landlord_down")
        ]
    )
    cards_left = np.asarray(
        [
            infoset.num_cards_left_dict["landlord"] / 20.0,
            infoset.num_cards_left_dict["landlord_up"] / 17.0,
            infoset.num_cards_left_dict["landlord_down"] / 17.0,
        ],
        dtype=np.float32,
    )
    bomb_count = np.asarray(
        [min(float(infoset.bomb_num), 15.0) / 15.0],
        dtype=np.float32,
    )
    seat = np.zeros(2, dtype=np.float32)
    seat[POSITION_TO_FARMER_INDEX[position]] = 1.0

    history_encoding = _history_encoding or _public_history(
        infoset,
        history_length,
        deal_seed=deal_seed,
        intervention=trace_intervention,
    )
    if normalized_variant in {"H", "X"}:
        history = history_encoding.values
    else:
        # L has the same dimensionality and network capacity.  Only the
        # ordered public-history block is removed; the current public snapshot
        # above remains available.
        history = np.zeros(
            int(history_length) * HISTORY_EVENT_DIM,
            dtype=np.float32,
        )

    observation = np.concatenate(
        [
            own_hand,
            aggregate_unseen,
            public_bottom,
            last_action,
            played,
            cards_left,
            bomb_count,
            seat,
            history,
        ]
    ).astype(np.float32, copy=False)
    expected_dim = actor_observation_dim(history_length)
    if observation.shape != (expected_dim,):
        raise RuntimeError(
            f"unexpected actor observation shape {observation.shape}; "
            f"expected {(expected_dim,)}"
        )
    return observation


@dataclass(frozen=True)
class ActorView:
    observation: np.ndarray
    candidates: np.ndarray
    legal_actions: tuple[tuple[int, ...], ...]
    seat_index: int
    public_trace_length: int
    public_trace_truncated: bool
    trace_intervention_eligible_events: int = 0
    trace_intervention_erased_events: int = 0


def encode_actor_view(
    infoset,
    *,
    variant: str,
    history_length: int,
    deal_seed: int | None = None,
    trace_intervention: TraceInterventionSpec | None = None,
) -> ActorView:
    legal_actions = tuple(
        tuple(int(card) for card in action)
        for action in infoset.legal_actions
    )
    if not legal_actions:
        raise RuntimeError("Doudizhu state has no legal actions")
    candidates = np.stack(
        [cards_to_array(action) for action in legal_actions],
        axis=0,
    )
    position = str(infoset.player_position)
    history_encoding = _public_history(
        infoset,
        history_length,
        deal_seed=deal_seed,
        intervention=trace_intervention,
    )
    return ActorView(
        observation=encode_local_state(
            infoset,
            variant=variant,
            history_length=history_length,
            deal_seed=deal_seed,
            trace_intervention=trace_intervention,
            _history_encoding=history_encoding,
        ),
        candidates=candidates.astype(np.float32, copy=False),
        legal_actions=legal_actions,
        seat_index=POSITION_TO_FARMER_INDEX[position],
        public_trace_length=history_encoding.raw_length,
        public_trace_truncated=history_encoding.truncated,
        trace_intervention_eligible_events=(
            history_encoding.eligible_teammate_events
        ),
        trace_intervention_erased_events=(
            history_encoding.erased_teammate_events
        ),
    )


def encode_central_state(
    landlord_up_infoset,
    landlord_down_infoset,
    *,
    active_position: str,
    history_length: int,
) -> np.ndarray:
    """Training-only centralized state containing both farmer private views."""

    active_index = POSITION_TO_FARMER_INDEX[str(active_position)]
    active = np.zeros(2, dtype=np.float32)
    active[active_index] = 1.0
    # The critic always receives the public history.  This function is never
    # called by the deployed actor action path.
    up_state = encode_local_state(
        landlord_up_infoset,
        variant="H",
        history_length=history_length,
    )
    down_state = encode_local_state(
        landlord_down_infoset,
        variant="H",
        history_length=history_length,
    )
    return np.concatenate([up_state, down_state, active]).astype(
        np.float32,
        copy=False,
    )


def central_state_dim(history_length: int) -> int:
    return 2 * actor_observation_dim(history_length) + 2


def joint_action_array(action: np.ndarray, seat_index: int) -> np.ndarray:
    joint = np.zeros((2, ACTION_DIM), dtype=np.float32)
    joint[int(seat_index)] = np.asarray(action, dtype=np.float32)
    return joint.reshape(-1)
