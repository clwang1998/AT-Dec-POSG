"""Replay storage for variable legal-action sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .encoding import ACTION_DIM


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    candidates: np.ndarray
    seat_index: int
    central_state: np.ndarray
    joint_action: np.ndarray
    reward: float
    next_observation: np.ndarray
    next_candidates: np.ndarray
    next_seat_index: int
    next_central_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self._capacity = max(1, int(capacity))
        # A deque gives O(1) eviction but O(n) integer indexing.  Uniform
        # batch sampling therefore became progressively slower as a 100k
        # replay filled.  A fixed-size ring retains bounded storage while
        # making every sampled lookup O(1).
        self._storage: list[Transition] = []
        self._next_index = 0
        self._rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return len(self._storage)

    def add(self, transition: Transition) -> None:
        if len(self._storage) < self._capacity:
            self._storage.append(transition)
        else:
            self._storage[self._next_index] = transition
        self._next_index = (self._next_index + 1) % self._capacity

    def sample(self, batch_size: int) -> list[Transition]:
        if len(self._storage) < batch_size:
            raise ValueError("not enough replay transitions")
        indices = self._rng.choice(
            len(self._storage),
            size=int(batch_size),
            replace=False,
        )
        return [self._storage[int(index)] for index in indices]


def _pad_candidates(
    arrays: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    max_candidates = max(array.shape[0] for array in arrays)
    padded = np.zeros(
        (len(arrays), max_candidates, ACTION_DIM),
        dtype=np.float32,
    )
    mask = np.zeros((len(arrays), max_candidates), dtype=np.bool_)
    for row, candidates in enumerate(arrays):
        count = candidates.shape[0]
        padded[row, :count] = candidates
        mask[row, :count] = True
    return padded, mask


def collate_transitions(
    transitions: list[Transition],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    candidates, candidate_mask = _pad_candidates(
        [transition.candidates for transition in transitions]
    )
    next_candidates, next_candidate_mask = _pad_candidates(
        [transition.next_candidates for transition in transitions]
    )

    def tensor(array, *, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=device)

    return {
        "observation": tensor(
            np.stack([transition.observation for transition in transitions])
        ),
        "candidates": tensor(candidates),
        "candidate_mask": tensor(candidate_mask, dtype=torch.bool),
        "seat_index": tensor(
            np.asarray(
                [transition.seat_index for transition in transitions],
                dtype=np.int64,
            ),
            dtype=torch.long,
        ),
        "central_state": tensor(
            np.stack([transition.central_state for transition in transitions])
        ),
        "joint_action": tensor(
            np.stack([transition.joint_action for transition in transitions])
        ),
        "reward": tensor(
            np.asarray(
                [transition.reward for transition in transitions],
                dtype=np.float32,
            )
        ).unsqueeze(-1),
        "next_observation": tensor(
            np.stack(
                [transition.next_observation for transition in transitions]
            )
        ),
        "next_candidates": tensor(next_candidates),
        "next_candidate_mask": tensor(
            next_candidate_mask,
            dtype=torch.bool,
        ),
        "next_seat_index": tensor(
            np.asarray(
                [transition.next_seat_index for transition in transitions],
                dtype=np.int64,
            ),
            dtype=torch.long,
        ),
        "next_central_state": tensor(
            np.stack(
                [transition.next_central_state for transition in transitions]
            )
        ),
        "done": tensor(
            np.asarray(
                [transition.done for transition in transitions],
                dtype=np.float32,
            )
        ).unsqueeze(-1),
    }
