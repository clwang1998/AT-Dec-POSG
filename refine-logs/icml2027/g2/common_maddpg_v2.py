"""Opt-in common32 H/Belief with one actor optimizer step per replay batch.

The deployed actor and common32 replay schema are unchanged. V2 is a distinct
training recipe and checkpoint format: belief uses the original policy loss
plus a weighted supervised rank-count loss in one backward/clip/Adam step.
The frozen G1 adapter and the historical trainer are not modified.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import common_view as cv
from belief_actor import label_loss
from common_maddpg import CPU, HAgent as HAgentV1, HDeployment, _make_actor, _require
from common_replay import CRITIC_DIM, verify_h_row
from rebuttal_experiments.doudizhu.rebuttal_maddpg.networks import (
    make_joint_action, selected_action_embedding, soft_update,
    straight_through_greedy, straight_through_gumbel,
)
from rebuttal_experiments.doudizhu.rebuttal_maddpg.replay import Transition, collate_transitions


TRAINING_RECIPE = "common32-maddpg-joint-actor-v2"
DEPLOYMENT_FORMAT = "common32-actor-deployment-v2"
_ARMS = ("h", "belief")


def _collate(rows, arm):
    # Same current/next legal packets, chosen-action embedding and terminal
    # sentinel as G1. Privileged rank labels are kept out of the actor packet.
    transitions, labels = [], []
    for row in rows:
        verify_h_row(row)
        view, packet = row.frame.view, row.frame.packed
        seat = cv.SEATS[1:].index(view.seat)
        chosen = np.zeros((2, cv.SIZE), dtype=np.float32)
        chosen[seat] = packet.candidates[row.index]
        if row.terminal:
            next_observation = np.zeros(cv.H_DIM, dtype=np.float32)
            next_candidates = np.zeros((1, cv.SIZE), dtype=np.float32)
            next_seat = 0
            next_critic = np.zeros(CRITIC_DIM, dtype=np.float32)
        else:
            next_frame = row.next_frame
            next_observation = next_frame.packed.h
            next_candidates = next_frame.packed.candidates
            next_seat = cv.SEATS[1:].index(next_frame.view.seat)
            next_critic = row.next_critic
        transitions.append(Transition(
            observation=packet.h, candidates=packet.candidates, seat_index=seat,
            central_state=row.critic, joint_action=chosen.ravel(), reward=row.reward,
            next_observation=next_observation, next_candidates=next_candidates,
            next_seat_index=next_seat, next_central_state=next_critic, done=row.terminal,
        ))
        if arm == "belief":
            unseen = Counter(view.unseen)
            _require(row.label is not None and all(n <= unseen[r] for r, n in zip(cv.RANKS, row.label)),
                     "missing or invalid privileged belief rank label")
            labels.append(row.label)
        else:
            _require(row.label is None, "H must not receive a belief training label")
    batch = collate_transitions(transitions, device=CPU)
    targets = torch.tensor(labels, dtype=torch.long, device=CPU) if arm == "belief" else None
    return batch, targets


class HAgent(HAgentV1):
    """Same constructor/score/choose contract as G1; use this explicitly for V2."""

    def __init__(self, arm, *, seed=20261205, hidden_dim=256, actor_lr=1e-4, critic_lr=1e-4,
                 gamma=1.0, target_tau=0.005, belief_coef=1.0):
        super().__init__(arm, seed=seed, hidden_dim=hidden_dim, actor_lr=actor_lr,
                         critic_lr=critic_lr, gamma=gamma, target_tau=target_tau,
                         belief_coef=belief_coef)
        self._actor_optimizer_steps = 0
        self._critic_optimizer_steps = 0

    @property
    def optimizer_step_counts(self):
        return {"actor_policy_adam": self._actor_optimizer_steps,
                "critic_adam": self._critic_optimizer_steps,
                "actor_belief_adam": 0,
                "total": self._actor_optimizer_steps + self._critic_optimizer_steps}

    def update(self, rows):
        rows = tuple(rows)
        _require(bool(rows), "empty learner batch")
        batch, targets = _collate(rows, self.arm)
        return self._joint_update(batch, targets, len(rows))

    def _joint_update(self, batch, targets, rows):
        # An explicit opt-in transcription of DiscreteMADDPG.update. Keep its
        # TD target, target-greedy selection, critic step, Gumbel policy and
        # entropy terms. The only objective change is CE before the actor step.
        learner = self.learner
        before = self.optimizer_step_counts
        obs = batch["observation"]
        with torch.no_grad():
            next_logits = learner.target_actor(
                batch["next_observation"], batch["next_candidates"], batch["next_candidate_mask"],
            )
            next_selection = straight_through_greedy(next_logits, temperature=learner.gumbel_temperature)
            next_action = selected_action_embedding(next_selection, batch["next_candidates"])
            next_joint = make_joint_action(next_action, batch["next_seat_index"])
            target_q = batch["reward"] + learner.gamma * (1.0 - batch["done"]) * learner.target_critic(
                batch["next_central_state"], next_joint,
            )

        critic_state = batch["central_state"]
        predicted_q = learner.critic(critic_state, batch["joint_action"])
        critic_loss = F.smooth_l1_loss(predicted_q, target_q)
        _require(bool(critic_loss.isfinite()), "nonfinite critic loss")

        # This auxiliary forward sees the same legal current observations as
        # the actor. The actual hidden rank counts only enter the CE targets.
        belief_loss = None if targets is None else label_loss(self.actor.label_logits(obs), targets)
        if belief_loss is not None:
            _require(bool(belief_loss.isfinite()), "nonfinite belief loss")

        learner.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(learner.critic.parameters(), learner.max_grad_norm,
                                                error_if_nonfinite=True)
        learner.critic_optimizer.step()
        self._critic_optimizer_steps += 1

        critic_params = tuple(learner.critic.parameters())
        restore = tuple(p.requires_grad for p in critic_params)
        coefficient = self.belief_coef if targets is not None else 0.0
        try:
            for p in critic_params:
                p.requires_grad_(False)
            logits = self.actor(obs, batch["candidates"], batch["candidate_mask"])
            selection = straight_through_gumbel(logits, temperature=learner.gumbel_temperature)
            action = selected_action_embedding(selection, batch["candidates"])
            policy_q = learner.critic(critic_state, make_joint_action(action, batch["seat_index"]))
            probabilities = torch.softmax(logits, dim=-1)
            entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-8))).sum(dim=-1).mean()
            actor_loss = -policy_q.mean() - learner.entropy_coef * entropy
            actor_objective = actor_loss if not coefficient else actor_loss + coefficient * belief_loss
            _require(bool(actor_objective.isfinite()), "nonfinite joint actor objective")
            learner.actor_optimizer.zero_grad(set_to_none=True)
            actor_objective.backward()
            actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), learner.max_grad_norm,
                                                   error_if_nonfinite=True)
            learner.actor_optimizer.step()
            self._actor_optimizer_steps += 1
        finally:
            for p, setting in zip(critic_params, restore):
                p.requires_grad_(setting)

        soft_update(learner.target_actor, self.actor, learner.target_tau)
        soft_update(learner.target_critic, learner.critic, learner.target_tau)
        learner.updates += 1
        totals = self.optimizer_step_counts
        steps = {k: v - before[k] for k, v in totals.items()}
        _require(steps == {"actor_policy_adam": 1, "critic_adam": 1, "actor_belief_adam": 0, "total": 2},
                 "V2 did not execute the one-actor/one-critic schedule")
        stats = {"actor_loss": float(actor_loss.detach()),  # v1 meaning: policy term only
                 "actor_objective_loss": float(actor_objective.detach()),
                 "critic_loss": float(critic_loss.detach()),
                 "q_mean": float(predicted_q.detach().mean()),
                 "target_q_mean": float(target_q.detach().mean()),
                 "policy_entropy": float(entropy.detach()),
                 "actor_grad_norm": float(actor_grad), "critic_grad_norm": float(critic_grad)}
        _require(all(np.isfinite(v) for v in stats.values()), "nonfinite V2 statistic")
        return {**stats, "training_recipe": TRAINING_RECIPE, "updates": self.updates,
                "rows": rows, "belief_loss": None if belief_loss is None else float(belief_loss.detach()),
                "belief_coefficient": coefficient, "belief_loss_in_actor_objective": bool(coefficient),
                "belief_substeps": 0, "belief_loss_substeps": 0,
                "optimizer_steps": steps, "cumulative_optimizer_steps": totals,
                "target_actor_updates": 1, "target_critic_updates": 1}

    def save(self, path):
        # Deployment checkpoint only. The v2 recipe stamp is not a model input.
        with Path(path).open("xb") as handle:
            torch.save({"schema": cv.SCHEMA, "format": DEPLOYMENT_FORMAT, "recipe": TRAINING_RECIPE,
                        "arm": self.arm, "obs_dim": cv.H_DIM, "hidden_dim": self.hidden_dim,
                        "actor": self.actor.state_dict()}, handle)

    @classmethod
    def load(cls, path, *, arm):
        _require(platform.system() == "Linux" and arm in _ARMS, "invalid V2 deployment target")
        state = torch.load(path, map_location=CPU, weights_only=True)
        _require(isinstance(state, dict) and state.get("schema") == cv.SCHEMA
                 and state.get("format") == DEPLOYMENT_FORMAT and state.get("recipe") == TRAINING_RECIPE
                 and state.get("obs_dim") == cv.H_DIM and state.get("arm") == arm,
                 "wrong or unstamped V2 common32 actor checkpoint")
        hidden_dim = state.get("hidden_dim")
        _require(type(hidden_dim) is int and 2 <= hidden_dim <= 4096, "bad V2 deployment architecture")
        with torch.random.fork_rng(devices=[]):
            actor = _make_actor(arm, hidden_dim).to(CPU)
        actor.load_state_dict(state["actor"], strict=True)
        return HDeployment(actor)
