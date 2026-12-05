"""E2 prototype: a legal history actor with explicit, training-supervised rank beliefs."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rebuttal_experiments.doudizhu.rebuttal_maddpg.encoding import (
    ACTION_DIM, DEFAULT_HISTORY_LENGTH, actor_observation_dim, encode_actor_view,
)
from rebuttal_experiments.doudizhu.rebuttal_maddpg.networks import CandidateActor

RANKS = (*range(3, 15), 17, 20, 30)
DECK = Counter({r: 4 if r < 20 else 1 for r in RANKS})
PUBLIC_FIELDS = ("player_position", "player_hand_cards", "three_landlord_cards", "last_move",
                 "played_cards", "num_cards_left_dict", "bomb_num", "card_play_action_seq", "legal_actions")


def legal_view(infoset):
    """Same H view without using the engine's hidden partition or even its aggregate."""
    public = {key: getattr(infoset, key) for key in PUBLIC_FIELDS}
    remaining = DECK.copy()
    remaining.subtract(public["player_hand_cards"])
    for cards in public["played_cards"].values():
        remaining.subtract(cards)
    if any(v < 0 for v in remaining.values()):
        raise ValueError("inconsistent public card ledger")
    public["other_hand_cards"] = list(remaining.elements())
    return encode_actor_view(SimpleNamespace(**public), variant="H", history_length=DEFAULT_HISTORY_LENGTH)


def training_target(teammate_cards):
    """Privileged target builder, never invoked by the deployed actor."""
    counts = Counter(teammate_cards)
    if not counts <= DECK:
        raise ValueError("invalid hand")
    return np.asarray([counts[r] for r in RANKS], dtype=np.int64)


def label_loss(rank_logits, target):
    """Cross entropy on the 15 true teammate rank counts, including both jokers."""
    return F.cross_entropy(rank_logits.flatten(0, 1), target.flatten())


class BeliefActor(CandidateActor):
    def __init__(self, hidden_dim=256):
        super().__init__(actor_observation_dim(DEFAULT_HISTORY_LENGTH), hidden_dim)
        self.rank_head = nn.Linear(hidden_dim, len(RANKS) * 5)
        self.belief_to_state = nn.Linear(2 * ACTION_DIM, hidden_dim, bias=False)

    def belief(self, observation, state):
        # For each rank, U=unseen count is public, T=teammate and landlord=U-T.
        bits = observation[:, ACTION_DIM:2*ACTION_DIM]
        unseen = torch.cat([bits[:, :52].reshape(-1, 13, 4).sum(-1), bits[:, 52:]], -1).long()
        k = torch.arange(5, device=state.device)
        count = k[None, None, :]
        logits = self.rank_head(state).reshape(-1, len(RANKS), 5)
        logits = logits.masked_fill(count > unseen.unsqueeze(-1), torch.finfo(logits.dtype).min)
        probabilities = logits.softmax(dim=-1)
        def occupancy(counts):
            levels = k[1:]
            # P(rank count >= j), j=1..4 for ranks, j=1 for each joker.
            q = (probabilities.unsqueeze(-1) * (counts.unsqueeze(-1) >= levels)).sum(dim=2)
            return torch.cat([q[:, :13].flatten(1), q[:, 13:, 0]], -1)
        return logits, torch.cat([occupancy(count), occupancy(unseen.unsqueeze(-1) - count)], dim=-1)

    def forward(self, observation, candidates, mask):
        if mask.dtype != torch.bool or mask.shape != candidates.shape[:2] or not mask.any(dim=1).all():
            raise ValueError("nonempty boolean legal candidate mask required")
        state = self.observation_encoder(observation)
        _, belief = self.belief(observation, state)
        features = (state + self.belief_to_state(belief)).unsqueeze(1)
        logits = self.score_head(features + self.candidate_encoder(candidates)).squeeze(-1)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)

    def label_logits(self, observation):
        return self.belief(observation, self.observation_encoder(observation))[0]
