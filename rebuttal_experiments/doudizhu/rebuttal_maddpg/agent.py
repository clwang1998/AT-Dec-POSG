"""Discrete legal-action-masked MADDPG learner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .networks import (
    CandidateActor,
    CentralCritic,
    clone_target,
    make_joint_action,
    selected_action_embedding,
    soft_update,
    straight_through_greedy,
    straight_through_gumbel,
)


@dataclass(frozen=True)
class UpdateStats:
    actor_loss: float
    critic_loss: float
    q_mean: float
    target_q_mean: float
    policy_entropy: float


class DiscreteMADDPG:
    """Parameter-shared farmer actors with one centralized team critic."""

    def __init__(
        self,
        *,
        observation_dim: int,
        central_state_dim: int,
        hidden_dim: int,
        actor_lr: float,
        critic_lr: float,
        gamma: float,
        target_tau: float,
        gumbel_temperature: float,
        entropy_coef: float,
        max_grad_norm: float,
        device: torch.device,
    ):
        self.device = device
        self.gamma = float(gamma)
        self.target_tau = float(target_tau)
        self.gumbel_temperature = float(gumbel_temperature)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)

        self.actor = CandidateActor(observation_dim, hidden_dim).to(device)
        self.critic = CentralCritic(central_state_dim, hidden_dim).to(device)
        self.target_actor = clone_target(self.actor).to(device)
        self.target_critic = clone_target(self.critic).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=float(actor_lr),
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=float(critic_lr),
        )
        self.updates = 0

    @torch.no_grad()
    def act(
        self,
        observation: np.ndarray,
        candidates: np.ndarray,
        *,
        explore: bool,
    ) -> int:
        observation_tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        candidate_tensor = torch.as_tensor(
            candidates,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        mask = torch.ones(
            (1, candidates.shape[0]),
            dtype=torch.bool,
            device=self.device,
        )
        logits = self.actor(observation_tensor, candidate_tensor, mask)
        if explore:
            selection = straight_through_gumbel(
                logits,
                temperature=self.gumbel_temperature,
            )
            index = int(selection.argmax(dim=-1).item())
        else:
            index = int(logits.argmax(dim=-1).item())
        return index

    def update(self, batch: dict[str, torch.Tensor]) -> UpdateStats:
        with torch.no_grad():
            next_logits = self.target_actor(
                batch["next_observation"],
                batch["next_candidates"],
                batch["next_candidate_mask"],
            )
            next_selection = straight_through_greedy(
                next_logits,
                temperature=self.gumbel_temperature,
            )
            next_action = selected_action_embedding(
                next_selection,
                batch["next_candidates"],
            )
            next_joint_action = make_joint_action(
                next_action,
                batch["next_seat_index"],
            )
            target_q = batch["reward"] + (
                self.gamma
                * (1.0 - batch["done"])
                * self.target_critic(
                    batch["next_central_state"],
                    next_joint_action,
                )
            )

        predicted_q = self.critic(
            batch["central_state"],
            batch["joint_action"],
        )
        critic_loss = F.smooth_l1_loss(predicted_q, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(),
            self.max_grad_norm,
        )
        self.critic_optimizer.step()

        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        logits = self.actor(
            batch["observation"],
            batch["candidates"],
            batch["candidate_mask"],
        )
        selection = straight_through_gumbel(
            logits,
            temperature=self.gumbel_temperature,
        )
        selected_action = selected_action_embedding(
            selection,
            batch["candidates"],
        )
        policy_joint_action = make_joint_action(
            selected_action,
            batch["seat_index"],
        )
        policy_q = self.critic(
            batch["central_state"],
            policy_joint_action,
        )
        probabilities = torch.softmax(logits, dim=-1)
        policy_entropy = -(
            probabilities
            * torch.log(probabilities.clamp_min(1e-8))
        ).sum(dim=-1).mean()
        actor_loss = -policy_q.mean() - self.entropy_coef * policy_entropy
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(),
            self.max_grad_norm,
        )
        self.actor_optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)

        soft_update(self.target_actor, self.actor, self.target_tau)
        soft_update(self.target_critic, self.critic, self.target_tau)
        self.updates += 1
        return UpdateStats(
            actor_loss=float(actor_loss.detach().cpu()),
            critic_loss=float(critic_loss.detach().cpu()),
            q_mean=float(predicted_q.detach().mean().cpu()),
            target_q_mean=float(target_q.detach().mean().cpu()),
            policy_entropy=float(policy_entropy.detach().cpu()),
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target_actor.load_state_dict(state["target_actor"])
        self.target_critic.load_state_dict(state["target_critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.updates = int(state.get("updates", 0))

    def parameter_counts(self) -> dict[str, int]:
        actor_count = sum(parameter.numel() for parameter in self.actor.parameters())
        critic_count = sum(parameter.numel() for parameter in self.critic.parameters())
        return {
            "actor_trainable_parameters": actor_count,
            "critic_trainable_parameters": critic_count,
            "total_trainable_parameters": actor_count + critic_count,
            "target_parameters_excluded_from_total": actor_count + critic_count,
        }
