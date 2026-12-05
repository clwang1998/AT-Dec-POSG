"""Networks and differentiable dynamic-candidate selection."""

from __future__ import annotations

import copy

import torch
from torch import nn
import torch.nn.functional as F

from .encoding import ACTION_DIM


class CandidateActor(nn.Module):
    """Score a variable-size legal candidate set from one legal actor view."""

    def __init__(self, observation_dim: int, hidden_dim: int):
        super().__init__()
        self.observation_encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(ACTION_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.score_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        observation: torch.Tensor,
        candidates: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if observation.ndim != 2:
            raise ValueError("observation must have shape [batch, obs_dim]")
        if candidates.ndim != 3:
            raise ValueError("candidates must have shape [batch, candidates, 54]")
        if mask.shape != candidates.shape[:2]:
            raise ValueError("mask shape must match the candidate axes")
        if not torch.all(mask.any(dim=-1)):
            raise ValueError("every actor state must retain at least one candidate")
        state_features = self.observation_encoder(observation).unsqueeze(1)
        candidate_features = self.candidate_encoder(candidates)
        logits = self.score_head(state_features + candidate_features).squeeze(-1)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


class CentralCritic(nn.Module):
    """Training-only Q(s, a_up, a_down) critic."""

    def __init__(self, central_state_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(central_state_dim + 2 * ACTION_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        central_state: torch.Tensor,
        joint_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(torch.cat([central_state, joint_action], dim=-1))


def clone_target(module: nn.Module) -> nn.Module:
    target = copy.deepcopy(module)
    target.requires_grad_(False)
    target.eval()
    return target


def straight_through_gumbel(
    logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    return F.gumbel_softmax(
        logits,
        tau=max(float(temperature), 1e-4),
        hard=True,
        dim=-1,
    )


def straight_through_greedy(
    logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    scaled = logits / max(float(temperature), 1e-4)
    soft = torch.softmax(scaled, dim=-1)
    indices = soft.argmax(dim=-1)
    hard = F.one_hot(indices, num_classes=soft.shape[-1]).to(soft.dtype)
    return hard - soft.detach() + soft


def selected_action_embedding(
    selection: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    return torch.einsum("bk,bkd->bd", selection, candidates)


def make_joint_action(
    action_embedding: torch.Tensor,
    seat_index: torch.Tensor,
) -> torch.Tensor:
    seat_one_hot = F.one_hot(seat_index.long(), num_classes=2).to(
        action_embedding.dtype
    )
    return (
        seat_one_hot.unsqueeze(-1) * action_embedding.unsqueeze(1)
    ).flatten(start_dim=1)


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    tau_value = float(tau)
    for target_parameter, source_parameter in zip(
        target.parameters(),
        source.parameters(),
    ):
        target_parameter.mul_(1.0 - tau_value)
        target_parameter.add_(source_parameter, alpha=tau_value)

