"""Random, frozen CPU policy adapters for the G1 shared-input smoke.

This module only scores actions already packed by the shared contract. It is
not an evaluation policy, checkpoint loader, trainer, or performance test.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import platform
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True)
class SmokeModels:
    h: Any
    belief: Any
    dmc: Any


def _load_general_model():
    # Load the inference definitions without executing DMC.dmc.__init__ (that
    # package imports the training and evaluation stack).
    source = Path(__file__).resolve().parents[3] / "doudizhu" / "DMC" / "dmc" / "models.py"
    spec = spec_from_file_location("_g1_smoke_dmc_definitions", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the frozen GeneralModel source at {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GeneralModel


def make_models(*, seed: int = 20261205, hidden_dim: int = 256) -> SmokeModels:
    """Call after audit.load(); the model's random seed is not a deck seed."""
    if platform.system() != "Linux":
        raise RuntimeError("G1 inference smoke is intended for the approved cloud Linux CPU")
    import torch
    from torch import nn

    from common_view import H_DIM

    candidate_actor = import_module(
        "rebuttal_experiments.doudizhu.rebuttal_maddpg.networks"
    ).CandidateActor
    belief_actor = import_module("belief_actor").BeliefActor
    general_model = _load_general_model()
    # Keep model initialization separate from development deal generation.
    # fork_rng restores the CPU generator and does not initialize CUDA.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        h = candidate_actor(H_DIM, hidden_dim)
        belief = belief_actor(hidden_dim=hidden_dim)
        # The prototype sizes its first affine map for the old H160 encoding.
        # Keep the belief and scoring heads, replacing only that input shape.
        # The first 108 observations still use the prototype's own/unseen layout.
        belief.observation_encoder[0] = nn.Linear(H_DIM, hidden_dim)
        dmc = general_model()
    # A and A+B use the same random model weights in the smoke. B's auxiliary
    # output does not grant its deployed value head any additional information.
    for model in (h, belief, dmc):
        model.eval()
        model.requires_grad_(False)
    return SmokeModels(h=h, belief=belief, dmc=dmc)


def param_counts(models: SmokeModels) -> dict[str, int]:
    h = sum(p.numel() for p in models.h.parameters())
    belief = sum(p.numel() for p in models.belief.parameters())
    dmc = sum(p.numel() for p in models.dmc.parameters())
    return {"h": h, "belief": belief, "dmc_a": dmc, "dmc_ab": dmc}


def scores(models: SmokeModels, packed) -> dict:
    """Return one finite, CPU-only score per legal candidate per policy."""
    import numpy as np
    import torch

    from common_view import H_DIM

    n = len(packed.candidates)
    if n == 0:
        raise ValueError("G1 input must provide a nonempty legal candidate set")
    for name, a, shape in (
        ("h", packed.h, (H_DIM,)),
        ("candidates", packed.candidates, (n, 54)),
        ("dmc_z", packed.dmc_z, (n, 40, 54)),
        ("dmc_x", packed.dmc_x, (n, 15)),
    ):
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"invalid G1 packed input {name}")
    if not np.array_equal(packed.candidates, packed.dmc_z[:, 0, :]):
        raise ValueError("G1 model candidates must have identical encodings and ordering")

    with torch.inference_mode():
        # torch.tensor creates an owned copy; packed arrays may be read-only.
        obs = torch.tensor(packed.h, device="cpu").unsqueeze(0)
        actions = torch.tensor(packed.candidates, device="cpu").unsqueeze(0)
        legal = torch.ones((1, n), dtype=torch.bool, device="cpu")
        values = {
            "h": models.h(obs, actions, legal)[0],
            "belief": models.belief(obs, actions, legal)[0],
        }
        x = torch.tensor(packed.dmc_x, device="cpu")
        z = torch.tensor(packed.dmc_z, device="cpu")
        for name, enabled_b in (("dmc_a", False), ("dmc_ab", True)):
            flags = SimpleNamespace(enable_module_a=True, enable_module_b=enabled_b, exp_epsilon=0.0)
            parts = []
            for start in range(0, n, 32):
                parts.append(models.dmc(
                    z[start:start+32], x[start:start+32], return_value=True, flags=flags,
                    teacher_x=None, coord_input=None,
                )["values"])
            values[name] = torch.cat(parts, dim=0).reshape(n)
        result = {}
        for name, v in values.items():
            if v.device.type != "cpu" or v.shape != (n,) or not bool(v.isfinite().all()):
                raise ValueError(f"non-CPU, malformed, or nonfinite {name} scores")
            result[name] = v.numpy().copy()
        return result
