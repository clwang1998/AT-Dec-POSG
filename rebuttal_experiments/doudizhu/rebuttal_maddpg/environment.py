"""Fixed-role farmer-team environment adapter."""

from __future__ import annotations

from collections import Counter

import numpy as np

from DMC.env.env import DummyAgent, deck
from DMC.env.game import GameEnv


class FixedRoleFarmerEnv:
    """Train both farmers against one frozen landlord policy.

    Roles are intentionally fixed and bidding is omitted.  This is a narrow
    controlled baseline, not a replacement for the paper's full bidding-enabled
    protocol.
    """

    def __init__(self, landlord_opponent, seed: int):
        self.landlord_opponent = landlord_opponent
        self.rng = np.random.default_rng(int(seed))
        self.players = {
            position: DummyAgent(position)
            for position in ("landlord", "landlord_up", "landlord_down")
        }
        self.game = GameEnv(self.players)

    def reset(self, deck_cards=None):
        self.game.reset()
        if deck_cards is None:
            shuffled_deck = list(deck)
            self.rng.shuffle(shuffled_deck)
        else:
            shuffled_deck = [int(card) for card in deck_cards]
            if len(shuffled_deck) != len(deck):
                raise ValueError("a paired evaluation deck must contain 54 cards")
            if Counter(shuffled_deck) != Counter(deck):
                raise ValueError("paired evaluation deck has the wrong card multiset")
        card_play_data = {
            "landlord": sorted(shuffled_deck[:20]),
            "landlord_up": sorted(shuffled_deck[20:37]),
            "landlord_down": sorted(shuffled_deck[37:54]),
            "three_landlord_cards": sorted(shuffled_deck[17:20]),
        }
        self.game.card_play_init(card_play_data)
        for position in ("landlord", "landlord_up", "landlord_down"):
            infoset = self.game.info_sets[position]
            infoset.bid_info = np.zeros((4, 3), dtype=np.int8)
            infoset.multiply_info = np.asarray([1, 0, 0], dtype=np.int8)
        self.game.game_infoset = self.game.get_infoset()
        return self.game.game_infoset

    def rng_state(self) -> dict[str, object]:
        return self.rng.bit_generator.state

    def set_rng_state(self, state: dict[str, object]) -> None:
        self.rng.bit_generator.state = state

    @property
    def done(self) -> bool:
        return bool(self.game.game_over)

    @property
    def acting_position(self) -> str:
        return str(self.game.acting_player_position)

    @property
    def infoset(self):
        return self.game.game_infoset

    def infoset_for_position(self, position: str):
        return self.game.get_infoset_for_position(position)

    def landlord_action(self) -> list[int]:
        if self.acting_position != "landlord":
            raise RuntimeError("landlord_action called outside landlord turn")
        return self.landlord_opponent.act(self.infoset)

    def step(self, action: list[int]) -> tuple[bool, float]:
        position = self.acting_position
        normalized_action = [int(card) for card in action]
        if normalized_action not in self.infoset.legal_actions:
            raise ValueError(
                f"illegal action selected for {position}: {normalized_action}"
            )
        self.players[position].set_action(normalized_action)
        self.game.step()
        if not self.game.game_over:
            return False, 0.0
        reward = float(self.game.player_utility_dict["farmer"])
        return True, reward

    @property
    def farmer_adp_score(self) -> float:
        """Farmer-side deal points used by the legacy evaluation script.

        The fixed-role slice has no bidding/multiply phase.  The farmer team
        therefore receives +/-2 times the bomb multiplier, matching the
        `2 * num_scores['farmer'] / num_games` convention in DMC evaluation.
        """

        if not self.game.game_over:
            raise RuntimeError("ADP score is available only after a game")
        utility = float(self.game.player_utility_dict["farmer"])
        return 2.0 * utility * (2.0 ** int(self.game.bomb_num))
