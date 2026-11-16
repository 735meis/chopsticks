"""Runtime RL landing policy: a pure-numpy forward pass of the exported PPO actor (no torch at serve time)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

POLICY_PATH = Path(__file__).resolve().parent / "artifacts" / "landing" / "policy.npz"


class MLPPolicy:
    """tanh MLP: obs -> hidden (tanh) ... -> linear action mean. Weights W{i} (out×in), b{i}."""

    def __init__(self, weights: dict):
        n = sum(1 for k in weights if k.startswith("W"))
        self.layers = [(np.asarray(weights[f"W{i}"], np.float64), np.asarray(weights[f"b{i}"], np.float64))
                       for i in range(n)]

    def __call__(self, obs) -> np.ndarray:
        h = np.asarray(obs, np.float64)
        for W, b in self.layers[:-1]:
            h = np.tanh(W @ h + b)
        W, b = self.layers[-1]
        return W @ h + b


class RLLander:
    """Same interface as PIDLander: reset(), act(obs) -> 4 actions in [-1, 1] (deterministic mean action).

    Residual mode (policy.npz holds ``res_scale``): the PID flies and the network adds a learned correction,
    a = clip(pid(obs) + res_scale * net([obs, pid(obs)]), -1, 1). A zero network output is exactly the PID.
    """
    name = "rl"

    def __init__(self, path: str | Path | None = None, weights: dict | None = None):
        if weights is None:
            with np.load(path or POLICY_PATH) as d:
                weights = {k: d[k] for k in d.files if k != "meta"}
        self.policy = MLPPolicy({k: v for k, v in weights.items() if k[0] in "Wb"})
        self.res_scale = float(weights["res_scale"]) if "res_scale" in weights else None
        self.base = None
        if self.res_scale is not None:
            from ml.pid_controller import PIDLander
            self.base = PIDLander()

    def reset(self):
        if self.base is not None:
            self.base.reset()

    def act(self, obs) -> np.ndarray:
        if self.base is None:
            return np.clip(self.policy(obs), -1.0, 1.0)
        a0 = self.base.act(obs)
        return np.clip(a0 + self.res_scale * self.policy(np.concatenate([obs, a0])), -1.0, 1.0)
