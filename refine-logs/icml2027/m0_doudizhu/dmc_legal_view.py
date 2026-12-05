"""M0 candidate adapter for DMC GeneralModel, not an installed production path.

Call in a process using the top-level doudizhu/DMC package. Only the acting
hand, public quantities and legal candidates may cross this function boundary.
"""
from collections import Counter
from types import SimpleNamespace

import numpy as np
from DMC.env.env import (_action_seq_list2array, _cards2array,
                         _get_one_hot_array, _process_action_seq, deck)
from rebuttal_maddpg.encoding import should_erase_teammate_event, teammate_position

SEATS = ('landlord', 'landlord_up', 'landlord_down')
FIELDS = ('player_position', 'player_hand_cards', 'legal_actions', 'bid_info',
          'multiply_info', 'three_landlord_cards', 'played_cards',
          'num_cards_left_dict', 'card_play_action_seq')
WINDOW = 32  # Existing DMC shape (1 candidate + 7 state + 32 historical rows).


def public_projection(info):
    return SimpleNamespace(**{k: getattr(info, k) for k in FIELDS})


def encode_public(info, *, erase=None, deal_seed=None):
    # Aggregate unseen cards are reconstructible from public cards and own
    # hand. Do not fetch the simulator's exact hidden partitions or its
    # precomputed ``other_hand_cards`` (also derived from those partitions).
    known = Counter(info.player_hand_cards)
    for seat in SEATS:
        known.update(info.played_cards[seat])
    remaining = Counter(deck)
    remaining.subtract(known)
    if any(n < 0 for n in remaining.values()):
        raise ValueError('own/public history contains more than the canonical deck')
    counts = np.concatenate([_get_one_hot_array(info.num_cards_left_dict[p], n)
                             for p, n in zip(SEATS, (20, 17, 17))])
    static = [counts, _cards2array(info.player_hand_cards),
              _cards2array(list(remaining.elements())), _cards2array(info.three_landlord_cards),
              *(_cards2array(info.played_cards[p]) for p in SEATS)]
    trace = info.card_play_action_seq
    history = _action_seq_list2array(_process_action_seq(trace, WINDOW))
    if erase is not None and erase.probability:
        if deal_seed is None or info.player_position not in SEATS[1:]:
            raise ValueError('receiver erasure requires farmer position and game seed')
        teammate = teammate_position(info.player_position)
        # _process_action_seq reverses the available suffix, then left-pads.
        pad = max(0, WINDOW - len(trace))
        for offset in range(min(WINDOW, len(trace))):
            index = len(trace) - 1 - offset
            if trace[index][0] == teammate and should_erase_teammate_event(
                spec=erase, deal_seed=deal_seed, receiver_position=info.player_position,
                absolute_event_index=index,
            ):
                history[pad + offset] = -1  # original padding marker; pass = 0
    z = np.vstack([*static, history])
    a = np.vstack([_cards2array(move) for move in info.legal_actions])
    z_batch = np.concatenate([a[:, None, :], np.broadcast_to(z, (len(a), *z.shape))], axis=1)
    x = np.concatenate([np.ravel(info.bid_info), np.ravel(info.multiply_info)])
    # Match the production tensor's memory layout, as well as values: some
    # CPU convolution kernels accumulate in a different order for strided input.
    return {'z_batch': np.ascontiguousarray(z_batch, dtype=np.float32),
            'x_batch': np.tile(x, (len(a), 1)).astype(np.float32),
            'legal_actions': info.legal_actions}
