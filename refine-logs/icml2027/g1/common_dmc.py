"""Opt-in fixed-role common32 DMC A / A+B learner and deployment.

Uses the actual GeneralModel and its return, teacher, belief and coordination
heads. This is a synchronous fixed-role learner with caller-supplied completed
episode returns, not the legacy asynchronous PER, bidding or league trainer.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import common_view as cv
from common_actors import _load_general_model
from common_replay import SCHEMA, action_for, verify_decision, verify_dmc_row


ARMS = ("dmc_a", "dmc_ab")
CHECKPOINT_FORMAT = "g1-common32-dmc-v1"


@dataclass(frozen=True)
class DmcLabels:
    teacher_x: tuple
    primary: tuple
    secondary: tuple
    receiver: tuple
    sender: tuple


def _sender_target(own, action):
    before = Counter(own)
    played = Counter(action)
    if not played <= before:
        raise ValueError("sender target action not contained in the pre-action hand")
    # Count cards, then re-encode. Subtracting thermometer bits directly would
    # turn count 3 minus count 1 into [0,1,1,0] instead of [1,1,0,0].
    after = tuple(sorted((before - played).elements()))
    return tuple(cv._bits(after))


def labels(info, action) -> DmcLabels:
    """Training-only privileged targets from the real pre-action simulator."""
    from DMC.env.env import _get_teacher_targets

    seat = info.player_position
    if seat not in cv.SEATS[1:]:
        raise ValueError("DMC labels require an acting farmer")
    teacher, primary, secondary, receiver = _get_teacher_targets(info, seat)
    return DmcLabels(
        *(tuple(float(x) for x in value) for value in (teacher, primary, secondary, receiver)),
        _sender_target(info.player_hand_cards, action),
    )


def _validated_labels(row):
    item = row.labels
    if type(item) is not DmcLabels:
        raise ValueError("missing typed DMC training labels")
    for name, width in (("teacher_x", 342), ("primary", 54), ("secondary", 54),
                        ("receiver", 54), ("sender", 54)):
        vector = getattr(item, name)
        if type(vector) is not tuple or len(vector) != width or any(
            type(v) not in (float, int) or not math.isfinite(v) for v in vector
        ):
            raise ValueError("malformed DMC training label: " + name)
        if name != "teacher_x":
            cv._from_bits(np.asarray(vector))
    if item.sender != _sender_target(row.frame.view.own, action_for(row.frame, row.index)):
        raise ValueError("speaker target must follow the action recorded for this actor")
    landlord = cv._from_bits(np.asarray(item.primary))
    teammate = cv._from_bits(np.asarray(item.secondary))
    friend_seat = cv.SEATS[2] if row.frame.view.seat == cv.SEATS[1] else cv.SEATS[1]
    if (len(landlord) != row.frame.view.remaining[0] or
            len(teammate) != row.frame.view.remaining[cv.SEATS.index(friend_seat)] or
            Counter(landlord) + Counter(teammate) != Counter(row.frame.view.unseen)):
        raise ValueError("privileged training labels disagree with the pre-action public ledger")
    expected_receiver = item.secondary  # hidden order: landlord, then teammate
    if item.receiver != expected_receiver:
        raise ValueError("receiver target is not the teammate's pre-action hand")
    return item


def _input_sha(z, x):
    h = sha256(b"common32-dmc-learner-input-v1\0")
    for a in (z, x):
        a = np.ascontiguousarray(a, dtype="<f4")
        h.update(str(a.shape).encode("ascii") + b"\0" + a.tobytes())
    return h.hexdigest()


def _module_grad_norm(module):
    norms = [float(p.grad.detach().norm()) for p in module.parameters() if p.grad is not None]
    return math.hypot(*norms)


class DmcAgent:
    def __init__(self, arm, seed=20261205, *, lr=1e-4):
        if platform.system() != "Linux":
            raise RuntimeError("opt-in DMC development adapter runs only on the Linux cloud CPU")
        if arm not in ARMS:
            raise ValueError("only DMC A and A+B fixed-role arms are implemented")
        if not 0 < lr < float("inf"):
            raise ValueError("invalid learner rate")
        self.arm = arm
        self._lr = float(lr)
        self.flags = SimpleNamespace(enable_module_a=True, enable_module_b=arm == "dmc_ab",
                                     enable_module_c=False, exp_epsilon=0.0)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.model = _load_general_model()()
        self.optimizer = torch.optim.RAdam(self.model.parameters(), lr=self._lr, eps=1e-8)
        self.updates = 0
        self.model.eval()

    def score(self, frame):
        """Deployment path: the policy sees only a validated actor packet."""
        p = verify_decision(frame).packed
        self.model.eval()
        with torch.inference_mode():
            z = torch.tensor(p.dmc_z, dtype=torch.float32, device="cpu")
            x = torch.tensor(p.dmc_x, dtype=torch.float32, device="cpu")
            scores = np.concatenate([
                self.model(z[i:i+32], x[i:i+32], return_value=True,
                           flags=self.flags, teacher_x=None, coord_input=None)["values"]
                .reshape(-1).numpy()
                for i in range(0, len(z), 32)
            ])
        if not np.isfinite(scores).all():
            raise ValueError("DMC deployment scores are nonfinite")
        return scores

    def update(self, rows):
        """Train from the exact rows captured when these actions were selected."""
        rows = tuple(rows)
        if not rows:
            raise ValueError("empty DMC update batch")
        # All provenance/schema/labels are checked before any forward pass,
        # including an eval pass, batch-normalization update or optimization.
        targets = [_validated_labels(verify_dmc_row(row)) for row in rows]
        z_np = np.stack([row.z for row in rows])
        x_np = np.stack([row.x for row in rows])
        z = torch.tensor(z_np, dtype=torch.float32, device="cpu")
        x = torch.tensor(x_np, dtype=torch.float32, device="cpu")
        y = torch.tensor([r.utility for r in rows], dtype=torch.float32, device="cpu")
        label_tensors = {n: torch.tensor([getattr(t, n) for t in targets],
                                         dtype=torch.float32, device="cpu")
                         for n in ("teacher_x", "primary", "secondary", "receiver", "sender")}
        self.model.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            # Only source of z/x is the actor-confirmed replay row. No simulator
            # infoset or legacy env_output reconstruction is reachable here.
            o = self.model(z, x, return_value=True, flags=self.flags,
                           teacher_x=label_tensors["teacher_x"], coord_input=None)
            value = o["values"].squeeze(-1)
            teacher = o["teacher_values"].squeeze(-1)
            terms = {
                "value_loss": F.mse_loss(value, y),
                "teacher_loss": F.mse_loss(teacher, y),
                "distill_loss": F.mse_loss(value, teacher.detach()),
                "belief_loss": 0.5 * (
                    F.binary_cross_entropy_with_logits(o["belief_primary_logits"], label_tensors["primary"]) +
                    F.binary_cross_entropy_with_logits(o["belief_secondary_logits"], label_tensors["secondary"])
                ),
            }
            loss = (terms["value_loss"] + 0.5 * terms["teacher_loss"] +
                    0.25 * terms["distill_loss"] + 0.05 * terms["belief_loss"])
            if self.flags.enable_module_b:
                terms["coord_sender_loss"] = F.binary_cross_entropy_with_logits(
                    o["coord_sender_logits"], label_tensors["sender"])
                terms["coord_receiver_loss"] = F.binary_cross_entropy_with_logits(
                    o["coord_receiver_logits"], label_tensors["receiver"])
                loss = loss + 0.05 * (terms["coord_sender_loss"] + terms["coord_receiver_loss"])
            if not torch.isfinite(loss):
                raise ValueError("DMC training loss is nonfinite")
            loss.backward()
            head_grad_norms = {
                name: _module_grad_norm(getattr(self.model, name))
                for name in ("value_head", "teacher_value_head", "belief_primary_head",
                             "belief_secondary_head", "coord_sender_head", "coord_receiver_head")
            }
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 40., error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
        finally:
            self.model.eval()
        return {
            **{k: float(v.detach()) for k, v in terms.items()},
            "loss": float(loss.detach()), "grad_norm": float(grad_norm), "rows": len(rows),
            "coord_loss_enabled": self.flags.enable_module_b,
            "head_grad_norms": head_grad_norms,
            "learner_input_sha256": _input_sha(z.numpy(), x.numpy()),
            "selected_row_sha256": [row.selected_input_sha256 for row in rows],
        }

    def save(self, path):
        with Path(path).open("xb") as handle:
            torch.save({
                "format": CHECKPOINT_FORMAT, "schema": SCHEMA, "arm": self.arm, "lr": self._lr,
                "state_dict": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "updates": self.updates,
            }, handle)

    @classmethod
    def load(cls, path, *, arm):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(raw, dict) or raw.get("format") != CHECKPOINT_FORMAT or
                raw.get("schema") != SCHEMA or raw.get("arm") != arm):
            raise ValueError("legacy, incompatible or unstamped DMC checkpoint")
        if type(raw.get("updates")) is not int or raw["updates"] < 0:
            raise ValueError("bad DMC checkpoint update count")
        agent = cls(arm, lr=raw["lr"])
        agent.model.load_state_dict(raw["state_dict"], strict=True)
        agent.optimizer.load_state_dict(raw["optimizer"])
        agent.updates = raw["updates"]
        return agent
