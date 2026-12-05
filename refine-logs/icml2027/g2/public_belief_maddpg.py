"""Opt-in, fixed-role common32 MADDPG for the P0, R32 and Rsnap actors.

This recipe keeps the V2 one-actor/one-critic step, legal packet, reward and
target rules. Its public prior requires a live game state, so terminal rows
are never forwarded through the target actor (their continuation is zero).
Neither this module nor the frozen adapters supply an experiment entry point.
"""
from __future__ import annotations

import math
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import common_view as cv
from common_maddpg import CPU, HDeployment, _packet, _require
from common_maddpg_v2 import HAgent as JointHAgent, _collate
from public_belief_actor import ACTOR_SCHEMA, N_CLASSES, VARIANTS, make_public_belief_actor
from rebuttal_experiments.doudizhu.rebuttal_maddpg.networks import (
    clone_target, make_joint_action, selected_action_embedding, soft_update,
    straight_through_greedy, straight_through_gumbel,
)


TRAINING_RECIPE = "common32-maddpg-public-belief-joint-v1"
DEPLOYMENT_FORMAT = "common32-public-belief-actor-deployment-v1"
_STEP_DELTA = {"actor_policy_adam": 1, "critic_adam": 1, "actor_belief_adam": 0, "total": 2}
_CHECKPOINT_KEYS = {"format", "recipe", "schema", "actor_schema", "variant", "obs_dim", "hidden_dim", "actor"}


def _scalar(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0.,
             f"{name} must be finite and nonnegative")
    return float(value)


def _rank_probabilities(actor, frame):
    observation = torch.tensor(_packet(frame).h, device=CPU)[None]
    with torch.inference_mode():
        p = actor.label_logits(observation).softmax(dim=-1)[0]
    _require(p.shape == (len(cv.RANKS), N_CLASSES) and bool(p.isfinite().all()),
             "invalid public belief count probabilities")
    return p.numpy().copy()


class PublicBeliefDeployment(HDeployment):
    """Action and probability APIs both consume a verified legal Decision only."""

    @property
    def variant(self):
        return self.actor.variant

    def rank_probabilities(self, frame):
        return _rank_probabilities(self.actor, frame)


class PublicBeliefAgent(JointHAgent):
    def __init__(self, variant, *, seed=20261205, hidden_dim=256, actor_lr=1e-4, critic_lr=1e-4,
                 gamma=1.0, target_tau=0.005, belief_coef=None, shrinkage=0.):
        _require(type(variant) is str and variant in VARIANTS, "unknown public belief learner variant")
        _require(type(hidden_dim) is int and 2 <= hidden_dim <= 4096, "invalid public belief actor width")
        coefficient = (0. if variant == "p0" else 1.) if belief_coef is None else belief_coef
        coefficient = _scalar(coefficient, "belief coefficient")
        shrinkage = _scalar(shrinkage, "public belief shrinkage")
        _require(variant != "p0" or (coefficient == 0. and shrinkage == 0.),
                 "fixed public prior P0 cannot have a supervised loss configuration")
        # Let V2 construct the actual historical critic and bookkeeping, then
        # replace both policies and the actor optimizer before any use. R32
        # and Rsnap with the same seed have identical initialized weights.
        super().__init__("h", seed=seed, hidden_dim=hidden_dim, actor_lr=actor_lr,
                         critic_lr=critic_lr, gamma=gamma, target_tau=target_tau, belief_coef=coefficient)
        self.arm = self.variant = variant
        self.shrinkage = shrinkage
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.learner.actor = make_public_belief_actor(variant, hidden_dim=hidden_dim).to(CPU)
        self.learner.target_actor = clone_target(self.actor)
        self.learner.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))

    def rank_probabilities(self, frame):
        return _rank_probabilities(self.actor, frame)

    def update(self, rows):
        rows = tuple(rows)
        _require(bool(rows), "empty public belief learner batch")
        if self.variant == "p0":
            # The H collator enforces `row.label is None` after verifying the
            # stamped row itself; P0 never calls actor.supervised_terms.
            batch, labels = _collate(rows, "h")
        else:
            batch, labels = _collate(rows, "belief")
        return self._joint_update(batch, labels, len(rows))

    def _joint_update(self, batch, targets, rows):
        learner, obs = self.learner, batch["observation"]
        before = self.optimizer_step_counts
        _require((targets is None) == (self.variant == "p0"), "wrong supervision boundary for public belief variant")

        # Validate shape, total rank count, and full public support before
        # changing optimizer state, refreshing targets, or sampling Gumbel RNG.
        # Only the CE path gets the hidden targets; neither action network does.
        terms = None if targets is None else self.actor.supervised_terms(obs, targets, shrinkage=self.shrinkage)
        if terms is not None:
            _require(set(terms) == {"nll", "kl_prior", "loss"} and
                     all(t.ndim == 0 and bool(t.isfinite()) for t in terms.values()),
                     "nonfinite or malformed public belief supervision terms")

        # Terminal rows legitimately have no observation, candidate or
        # revealed side information at t+1. Filter before the public-prior
        # decoder, keep all collated candidate columns and masks unchanged,
        # and do not call either target network for an all-terminal batch.
        live = batch["done"][:, 0] == 0
        live_count = int(live.sum())
        with torch.no_grad():
            continuation = torch.zeros_like(batch["reward"])
            if live_count:
                next_candidates = batch["next_candidates"][live]
                next_logits = learner.target_actor(batch["next_observation"][live], next_candidates,
                                                   batch["next_candidate_mask"][live])
                next_selection = straight_through_greedy(next_logits, temperature=learner.gumbel_temperature)
                next_action = selected_action_embedding(next_selection, next_candidates)
                next_joint = make_joint_action(next_action, batch["next_seat_index"][live])
                continuation[live] = learner.target_critic(batch["next_central_state"][live], next_joint)
            target_q = batch["reward"] + learner.gamma * continuation

        state = batch["central_state"]
        predicted_q = learner.critic(state, batch["joint_action"])
        critic_loss = F.smooth_l1_loss(predicted_q, target_q)
        _require(bool(critic_loss.isfinite()), "nonfinite public belief critic loss")

        learner.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(learner.critic.parameters(), learner.max_grad_norm,
                                               error_if_nonfinite=True)
        learner.critic_optimizer.step()
        self._critic_optimizer_steps += 1

        critic_params = tuple(learner.critic.parameters())
        restore = tuple(p.requires_grad for p in critic_params)
        coefficient = self.belief_coef
        try:
            for p in critic_params:
                p.requires_grad_(False)
            logits = self.actor(obs, batch["candidates"], batch["candidate_mask"])
            policy = straight_through_gumbel(logits, temperature=learner.gumbel_temperature)
            action = selected_action_embedding(policy, batch["candidates"])
            policy_q = learner.critic(state, make_joint_action(action, batch["seat_index"]))
            probabilities = torch.softmax(logits, dim=-1)
            entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-8))).sum(-1).mean()
            actor_loss = -policy_q.mean() - learner.entropy_coef * entropy
            # Keep supervised float64 arithmetic through the joint objective;
            # gradient accumulation into float32 parameters is handled by Torch.
            objective = actor_loss if not coefficient else actor_loss + coefficient * terms["loss"]
            _require(bool(objective.isfinite()), "nonfinite public belief actor objective")
            learner.actor_optimizer.zero_grad(set_to_none=True)
            objective.backward()
            actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), learner.max_grad_norm,
                                                  error_if_nonfinite=True)
            head = self.actor.rank_head
            rank_grad = None if head is None else math.hypot(*(float(p.grad.detach().norm())
                                                                for p in head.parameters() if p.grad is not None))
            learner.actor_optimizer.step()
            self._actor_optimizer_steps += 1
        finally:
            for p, setting in zip(critic_params, restore):
                p.requires_grad_(setting)

        soft_update(learner.target_actor, self.actor, learner.target_tau)
        soft_update(learner.target_critic, learner.critic, learner.target_tau)
        learner.updates += 1
        totals = self.optimizer_step_counts
        steps = {key: value - before[key] for key, value in totals.items()}
        _require(steps == _STEP_DELTA, "public belief learner did not execute the one-actor/one-critic schedule")
        stats = {"actor_loss": float(actor_loss.detach()), "actor_objective_loss": float(objective.detach()),
                 "critic_loss": float(critic_loss.detach()), "q_mean": float(predicted_q.detach().mean()),
                 "target_q_mean": float(target_q.mean()), "policy_entropy": float(entropy.detach()),
                 "actor_grad_norm": float(actor_grad), "critic_grad_norm": float(critic_grad),
                 "rank_head_clipped_grad_norm": rank_grad,
                 "belief_nll": None if terms is None else float(terms["nll"].detach()),
                 "belief_kl_prior": None if terms is None else float(terms["kl_prior"].detach()),
                 "belief_loss": None if terms is None else float(terms["loss"].detach())}
        _require(all(v is None or np.isfinite(v) for v in stats.values()), "nonfinite public belief statistic")
        return {**stats, "training_recipe": TRAINING_RECIPE, "variant": self.variant,
                "updates": self.updates, "rows": rows, "belief_coefficient": coefficient,
                "belief_shrinkage": self.shrinkage, "belief_loss_in_actor_objective": bool(coefficient),
                "belief_substeps": 0, "belief_loss_substeps": 0, "optimizer_steps": steps,
                "cumulative_optimizer_steps": totals, "target_actor_updates": 1, "target_critic_updates": 1,
                "target_forward_rows": live_count, "terminal_target_forward_rows": 0,
                "terminal_zero_continuation_rows": rows - live_count}

    def save(self, path):
        """Save actor tensors and identity only; learner resume is unsupported."""
        with Path(path).open("xb") as handle:
            torch.save({"format": DEPLOYMENT_FORMAT, "recipe": TRAINING_RECIPE, "schema": cv.SCHEMA,
                        "actor_schema": ACTOR_SCHEMA, "variant": self.variant, "obs_dim": cv.H_DIM,
                        "hidden_dim": self.hidden_dim, "actor": self.actor.state_dict()}, handle)

    @classmethod
    def load(cls, path, *, arm=None, variant=None):
        if variant is None:
            variant = arm
        _require(platform.system() == "Linux" and type(variant) is str and variant in VARIANTS
                 and (arm is None or (type(arm) is str and arm == variant)),
                 "invalid public belief deployment variant")
        state = torch.load(path, map_location=CPU, weights_only=True)
        identity = {"format": DEPLOYMENT_FORMAT, "schema": cv.SCHEMA, "actor_schema": ACTOR_SCHEMA,
                    "recipe": TRAINING_RECIPE, "variant": variant, "obs_dim": cv.H_DIM}
        _require(type(state) is dict and set(state) == _CHECKPOINT_KEYS and all(
            type(state[key]) is type(value) and state[key] == value for key, value in identity.items()
        ), "wrong or unstamped public belief deployment checkpoint")
        hidden_dim, weights = state["hidden_dim"], state["actor"]
        _require(type(hidden_dim) is int and 2 <= hidden_dim <= 4096, "invalid saved public belief actor width")
        with torch.random.fork_rng(devices=[]):
            actor = make_public_belief_actor(variant, hidden_dim=hidden_dim).to(CPU)
        expected = actor.state_dict()
        _require(isinstance(weights, dict) and set(weights) == set(expected) and all(
            isinstance(t, torch.Tensor) and t.layout == torch.strided and t.device == CPU
            and t.dtype == expected[name].dtype and t.shape == expected[name].shape and bool(t.isfinite().all())
            for name, t in weights.items()), "invalid tensors in public belief checkpoint")
        actor.load_state_dict(weights, strict=True)
        return PublicBeliefDeployment(actor)
