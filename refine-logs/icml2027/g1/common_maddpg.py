"""Opt-in fixed-role common32 H / belief training and deployment.

Reuses the existing discrete MADDPG optimizer, target update and candidate
batching. The historical CLI/checkpoints keep their original schema. Call
after setting up the dedicated clean checkout's imports; never load historical
or untrusted checkpoints through this development adapter.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

import common_view as cv
from common_replay import CRITIC_DIM, verify_decision, verify_h_row
from belief_actor import BeliefActor, label_loss
from rebuttal_experiments.doudizhu.rebuttal_maddpg.agent import DiscreteMADDPG
from rebuttal_experiments.doudizhu.rebuttal_maddpg.networks import CandidateActor, clone_target
from rebuttal_experiments.doudizhu.rebuttal_maddpg.replay import Transition, collate_transitions


CPU = torch.device("cpu")
_FORMAT = "common32-actor-deployment-v1"
_ARMS = ("h", "belief")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _make_actor(arm, hidden_dim):
    if arm == "h":
        return CandidateActor(cv.H_DIM, hidden_dim)
    model = BeliefActor(hidden_dim=hidden_dim)
    # Keep the original belief/rank logic; common32 preserves own/unseen
    # as the first 108 coordinates. Resize only the input affine layer.
    model.observation_encoder[0] = nn.Linear(cv.H_DIM, hidden_dim)
    return model


def _packet(frame):
    return verify_decision(frame).packed


def _scores(actor, frame):
    packet = _packet(frame)
    with torch.inference_mode():
        observation = torch.tensor(packet.h, device=CPU)[None]
        candidates = torch.tensor(packet.candidates, device=CPU)[None]
        result = actor(observation, candidates,
                       torch.ones(candidates.shape[:2], dtype=torch.bool, device=CPU))[0]
    _require(result.shape == (len(packet.candidates),) and bool(result.isfinite().all()),
             "invalid common32 policy scores")
    return result.numpy().copy()


class HDeployment:
    """Actor-only runtime path: no critic state or privileged labels."""

    def __init__(self, actor):
        self.actor = actor.eval()
        self.actor.requires_grad_(False)

    def score(self, frame):
        return _scores(self.actor, frame)

    def choose(self, frame):
        return int(self.score(frame).argmax())


class HAgent:
    def __init__(self, arm, *, seed=20261205, hidden_dim=256, actor_lr=1e-4, critic_lr=1e-4,
                 gamma=1.0, target_tau=0.005, belief_coef=1.0):
        _require(platform.system() == "Linux", "G1 training adapter requires the cloud Linux CPU")
        _require(arm in _ARMS and isinstance(hidden_dim, int) and 2 <= hidden_dim <= 4096,
                 "invalid H/Belief architecture")
        _require(0 <= belief_coef < float("inf"), "invalid belief loss coefficient")
        self.arm, self.hidden_dim, self.belief_coef = arm, hidden_dim, float(belief_coef)
        # Restore caller RNG after seeded parameter init. Learner exploration
        # uses the ordinary discrete MADDPG random path, not dealer RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.learner = DiscreteMADDPG(
                observation_dim=cv.H_DIM, central_state_dim=CRITIC_DIM, hidden_dim=hidden_dim,
                actor_lr=actor_lr, critic_lr=critic_lr, gamma=gamma, target_tau=target_tau,
                gumbel_temperature=1.0, entropy_coef=1e-3, max_grad_norm=10.0, device=CPU,
            )
            if arm == "belief":
                self.learner.actor = _make_actor(arm, hidden_dim).to(CPU)
                self.learner.target_actor = clone_target(self.learner.actor)
                self.learner.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)

    @property
    def actor(self):
        return self.learner.actor

    @property
    def updates(self):
        return self.learner.updates

    def score(self, frame):
        return _scores(self.actor, frame)

    def choose(self, frame, *, explore=False):
        if not explore:
            return int(self.score(frame).argmax())
        packet = _packet(frame)
        # Existing act() uses tensor views; own a writable copy to avoid
        # forwarding immutable NumPy buffers to the framework.
        return self.learner.act(packet.h.copy(), packet.candidates.copy(), explore=True)

    def update(self, rows):
        rows = tuple(rows)
        _require(bool(rows), "empty learner batch")
        transitions, labels = [], []
        for row in rows:
            verify_h_row(row)
            view, packet = row.frame.view, row.frame.packed
            seat = cv.SEATS[1:].index(view.seat)
            chosen = np.zeros((2, cv.SIZE), dtype=np.float32)
            chosen[seat] = packet.candidates[row.index]
            if row.terminal:
                # Such tensors are shape-only sentinels; base MADDPG masks the target.
                obs2 = np.zeros(cv.H_DIM, np.float32)
                candidates2 = np.zeros((1, cv.SIZE), np.float32)
                seat2 = 0
                critic2 = np.zeros(CRITIC_DIM, np.float32)
            else:
                frame2 = row.next_frame
                packet2 = frame2.packed
                obs2, candidates2 = packet2.h, packet2.candidates
                seat2 = cv.SEATS[1:].index(frame2.view.seat)
                critic2 = row.next_critic
            transitions.append(Transition(
                observation=packet.h, candidates=packet.candidates, seat_index=seat,
                central_state=row.critic, joint_action=chosen.ravel(), reward=row.reward,
                next_observation=obs2, next_candidates=candidates2, next_seat_index=seat2,
                next_central_state=critic2, done=row.terminal,
            ))
            if self.arm == "belief":
                counts = Counter(view.unseen)
                _require(row.label is not None and len(row.label) == len(cv.RANKS) and
                         all(isinstance(n, (int, np.integer)) and 0 <= n <= counts[r]
                             for r, n in zip(cv.RANKS, row.label)),
                         "missing or invalid privileged belief rank label")
                labels.append(row.label)
            else:
                _require(row.label is None, "H must not receive a belief training label")
        batch = collate_transitions(transitions, device=CPU)
        # Use the original optimizer update without modifying the historical
        # algorithm. Belief adds a documented, separate supervised Adam step
        # *before* the standard actor/critic update; the normal target update
        # occurs once and includes the supervised change.
        belief_loss = None
        if self.arm == "belief":
            targets = torch.tensor(labels, dtype=torch.long, device=CPU)
            loss = label_loss(self.actor.label_logits(batch["observation"]), targets)
            _require(bool(loss.isfinite()), "nonfinite belief supervision loss")
            belief_loss = float(loss.detach())
            if self.belief_coef:
                self.learner.actor_optimizer.zero_grad(set_to_none=True)
                (self.belief_coef * loss).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.learner.max_grad_norm)
                self.learner.actor_optimizer.step()
        stats = asdict(self.learner.update(batch))
        _require(all(np.isfinite(value) for value in stats.values()), "nonfinite MADDPG loss/statistic")
        return {"updates": self.updates, "rows": len(rows), "belief_loss": belief_loss,
                "belief_substeps": int(self.arm == "belief" and self.belief_coef > 0), **stats}

    def save(self, path):
        # Deployment checkpoint only; training resumability cannot be inferred.
        with Path(path).open("xb") as handle:
            torch.save({"schema": cv.SCHEMA, "format": _FORMAT, "arm": self.arm,
                        "obs_dim": cv.H_DIM, "hidden_dim": self.hidden_dim,
                        "actor": self.actor.state_dict()}, handle)

    @classmethod
    def load(cls, path, *, arm):
        _require(platform.system() == "Linux" and arm in _ARMS, "invalid G1 deployment target")
        state = torch.load(path, map_location=CPU, weights_only=True)
        _require(isinstance(state, dict) and state.get("schema") == cv.SCHEMA and
                 state.get("format") == _FORMAT and state.get("obs_dim") == cv.H_DIM and
                 state.get("arm") == arm, "wrong or unstamped common32 actor checkpoint")
        hidden_dim = state.get("hidden_dim")
        _require(type(hidden_dim) is int and 2 <= hidden_dim <= 4096, "bad deployment architecture")
        with torch.random.fork_rng(devices=[]):
            actor = _make_actor(arm, hidden_dim).to(CPU)
        actor.load_state_dict(state["actor"], strict=True)
        return HDeployment(actor)
