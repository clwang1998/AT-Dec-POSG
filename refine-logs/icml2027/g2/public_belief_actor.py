"""Opt-in common32 development actors, with no simulator, file or checkpoint I/O.

P0 uses exact public-allocation rank marginals. R32/Rsnap add a shared-capacity
learned residual; Rsnap hides the ordered suffix from that residual only. These
are architecture candidates, not approved baselines or a joint card posterior.
Use the G1 Decision verifier at the runner boundary before packing to Torch.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn

from belief_actor import BeliefActor
import common_view as cv


VARIANTS = ("p0", "r32", "rsnap")
ACTOR_SCHEMA = "g2-common32-public-belief-v1"
N_RANKS = len(cv.RANKS)
N_CLASSES = 5
MAX_RESIDUAL = 4.0
MAX_CARDS = sum(cv.DECK.values())
CLASS_WIDTH = cv.SIZE
FOUR_COPY_WIDTH = 52


class PublicContext(NamedTuple):
    unseen: torch.Tensor           # [batch, 15], includes public bottom
    teammate_size: torch.Tensor   # [batch]
    remaining_bottom: torch.Tensor # [batch, 15], reserved for the landlord


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _check_observation(observation):
    _require(isinstance(observation, torch.Tensor) and observation.ndim == 2 and
             observation.shape[1] == cv.H_DIM and observation.shape[0] > 0 and
             observation.dtype in (torch.float32, torch.float64),
             "expected a nonempty float32/float64 common32 H observation [B,H_DIM]")


def _rank_counts(bits, field):
    _require(((bits == 0) | (bits == 1)).all(), f"{field}: nonbinary card thermometer")
    four_copy = bits[:, :FOUR_COPY_WIDTH].reshape(bits.shape[0], 13, 4)
    _require((four_copy[:, :, 1:] <= four_copy[:, :, :-1]).all(),
             f"{field}: noncanonical rank thermometer")
    return torch.cat((four_copy.sum(-1), bits[:, FOUR_COPY_WIDTH:]), dim=-1).long()


def public_context(observation: torch.Tensor) -> PublicContext:
    """Decode only the legal prior inputs (not history, candidate or private data).

    In the common32 H snapshot, normalized remaining sizes are ordered
    landlord, landlord_up, landlord_down; farmer one-hot bits are ordered
    landlord_up, landlord_down. For an up caller take the down size, and
    vice versa. The packed bottom bits mean still undiscarded public cards.
    """
    _check_observation(observation)
    unseen = _rank_counts(observation[:, CLASS_WIDTH:2*CLASS_WIDTH], "unseen")
    reserve = _rank_counts(observation[:, 2*CLASS_WIDTH:3*CLASS_WIDTH], "remaining bottom")
    normalized = observation[:, 6*CLASS_WIDTH:6*CLASS_WIDTH+3]
    seats = observation[:, 6*CLASS_WIDTH+3:cv.H_SNAPSHOT]
    _require(torch.isfinite(normalized).all() and
             ((normalized > 0) & (normalized <= 1)).all(),
             "remaining-size slots must be finite within (0,1]")
    _require(((seats == 0) | (seats == 1)).all() and (seats.sum(1) == 1).all(),
             "expected exactly one known farmer seat")
    caps = observation.new_tensor(cv.START, dtype=torch.float64)
    sizes = (normalized.double() * caps).round().long()
    expected = sizes.double() / caps
    # Accept a canonical float32 packet even if a caller widens it to float64.
    # Neither representation admits an arbitrary approximately integral size.
    canonical = ((expected.to(normalized.dtype) == normalized) |
                 (expected.float().to(normalized.dtype) == normalized))
    _require((sizes > 0).all() and (sizes <= caps).all() and
             canonical.all(),
             "remaining sizes are not canonical common32 normalized counts")
    teammate = torch.where(seats[:, 0] == 1, sizes[:, 2], sizes[:, 1])
    _require((reserve <= unseen).all() and (reserve.sum(1) <= 3).all() and
             (reserve.sum(1) <= sizes[:, 0]).all() and
             (unseen.sum(1) == sizes[:, 0] + teammate).all(),
             "remaining bottom/unseen ledger disagrees with public hand sizes")
    return PublicContext(unseen, teammate, reserve)


def _log_choose(n, k, table):
    # Mask illegal coordinates in the caller. Clamp dummy indexes only to
    # make evaluating the vectorized formula safe; it never grants support.
    r = (n-k).clamp(0, MAX_CARDS)
    return table[n] - table[k.clamp(0, MAX_CARDS)] - table[r]


def _log_prior(context: PublicContext) -> torch.Tensor:
    residual = context.unseen - context.remaining_bottom
    population = residual.sum(1)[:, None, None]
    successes = residual[:, :, None]
    remaining = population - successes
    draw = context.teammate_size[:, None, None]
    k = torch.arange(N_CLASSES, device=residual.device)[None, None, :]
    support = (k <= successes) & (draw-k >= 0) & (draw-k <= remaining)
    _require(support.any(dim=-1).all(), "no feasible public count for a rank")
    # Float64 bounded log-factorials avoid integer overflow and all invalid
    # gamma arguments; no sampling and no loops over decisions or ranks.
    table = torch.lgamma(torch.arange(MAX_CARDS+1, device=residual.device,
                                      dtype=torch.float64) + 1.)
    log = (_log_choose(successes, k, table) + _log_choose(remaining, draw-k, table) -
           _log_choose(population, draw, table))
    log = log.masked_fill(~support, -torch.inf)
    # The hypergeometric formula sums to one; this removes floating roundoff.
    return log - torch.logsumexp(log, dim=-1, keepdim=True)


def public_rank_log_prior(observation: torch.Tensor) -> torch.Tensor:
    """Return [B,15,5] float64 log hypergeometric marginals; impossible is -inf."""
    return _log_prior(public_context(observation))


def _sparse_rank_nll(log_probs, target, teammate_size):
    _require(isinstance(target, torch.Tensor) and target.dtype == torch.long and
             target.shape == log_probs.shape[:2] and target.device == log_probs.device,
             "target must be aligned int64 rank counts [B,15] on the logits device")
    _require(((target >= 0) & (target < N_CLASSES)).all(),
             "target has a rank count outside 0..4")
    _require((target.sum(-1) == teammate_size).all(),
             "target count total disagrees with the public teammate size")
    selected = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    _require(torch.isfinite(selected).all(), "target rank count is outside public support")
    # Exact sparse CE on valid entries only, never -inf * dense zero targets.
    return -selected.mean()


class PublicBeliefActor(BeliefActor):
    """Candidate actor using public rank marginals as an action-value feature."""

    schema = ACTOR_SCHEMA

    def __init__(self, variant: str, *, hidden_dim: int = 256):
        _require(variant in VARIANTS, "unknown public belief variant")
        _require(type(hidden_dim) is int and 2 <= hidden_dim <= 4096, "invalid actor width")
        super().__init__(hidden_dim=hidden_dim)
        self.variant = variant
        self.observation_encoder[0] = nn.Linear(cv.H_DIM, hidden_dim)
        if variant == "p0":
            # No dead residual params; do not call this arm capacity-matched.
            self.rank_head = None
        else:
            nn.init.zeros_(self.rank_head.weight)
            nn.init.zeros_(self.rank_head.bias)

    def _logits(self, observation, *, policy_state=None):
        context = public_context(observation)
        prior = _log_prior(context)
        if self.variant == "p0":
            return context, prior, prior
        if self.variant == "rsnap":
            # Preserve identical residual architecture and dimensions. The
            # vanilla action branch still uses its original common32 state.
            # Shared weights do not provide a per-decision bypass: they encode
            # a second tensor whose entire suffix has been replaced by zeros.
            residual_observation = torch.cat((observation[:, :cv.H_SNAPSHOT],
                                              torch.zeros_like(observation[:, cv.H_SNAPSHOT:])), dim=1)
            residual_state = self.observation_encoder(residual_observation)
        else:
            residual_state = (self.observation_encoder(observation) if policy_state is None else
                              policy_state)
        raw = self.rank_head(residual_state).reshape(-1, N_RANKS, N_CLASSES)
        _require(torch.isfinite(raw).all(), "nonfinite public belief residual")
        delta = MAX_RESIDUAL * torch.tanh(raw.double() / MAX_RESIDUAL)
        return context, prior, prior + delta

    def belief(self, observation, state):
        context, _, logits = self._logits(observation, policy_state=state)
        p = logits.softmax(-1)
        count = torch.arange(N_CLASSES, device=p.device)[None, None, :, None]
        levels = torch.arange(1, N_CLASSES, device=p.device)[None, None, None, :]

        def occupancy(rank_count):
            q = (p.unsqueeze(-1) * (rank_count >= levels)).sum(2)
            return torch.cat((q[:, :13].flatten(1), q[:, 13:, 0]), dim=-1)

        # Use all unseen cards for the landlord complement, including its
        # publicly known bottom cards; do NOT subtract that reservation twice.
        landlord_count = context.unseen[:, :, None, None] - count
        features = torch.cat((occupancy(count), occupancy(landlord_count)), dim=-1)
        return logits, features.to(state.dtype)

    def label_logits(self, observation):
        """Unnormalized sparse log weights; softmax gives deployed marginals."""
        return self._logits(observation)[2]

    def supervised_terms(self, observation, target, *, shrinkage: float = 0.0):
        """Learner-only sparse CE plus optional KL to the public allocation."""
        _require(self.variant != "p0", "fixed public prior must not consume hidden rank labels")
        _require(type(shrinkage) in (int, float) and math.isfinite(shrinkage) and shrinkage >= 0.,
                 "public belief shrinkage must be finite and nonnegative")
        context, prior, logits = self._logits(observation)
        log_probs = logits.log_softmax(-1)
        nll = _sparse_rank_nll(log_probs, target, context.teammate_size)
        outside = ~torch.isfinite(prior)
        log_ratio = log_probs.masked_fill(outside, 0.) - prior.masked_fill(outside, 0.)
        kl = (log_probs.exp() * log_ratio).sum(-1).mean()
        return {"nll": nll, "kl_prior": kl, "loss": nll + shrinkage * kl}


def make_public_belief_actor(variant: str, *, hidden_dim: int = 256) -> PublicBeliefActor:
    """Fresh opt-in actor; caller must stamp/check ACTOR_SCHEMA and variant."""
    return PublicBeliefActor(variant, hidden_dim=hidden_dim)
