"""Train the RL booster-catch policy.

    python -m ml.train_landing                        # residual PPO on top of the PID (default, ~6 min)
    python -m ml.train_landing --mode dagger          # older recipe: DAgger clone of the PID, then PPO
    python -m ml.train_landing --ppo-steps 200000     # quick smoke run
    python -m ml.eval_landing --controller rl         # held-out evaluation, same suites as the PID

Outputs in ml/artifacts/landing/:
    policy.npz             actor weights for the numpy runtime (ml/rl_policy.py, no torch at serve time)
    training_curves.json   DAgger iterations, PPO validation curve, curriculum stages, model selection

Method (default, --mode residual): residual policy learning
The tuned PID keeps flying and PPO learns a bounded correction on top of it:
    action = clip(pid(obs) + RES_SCALE * net([obs, pid(obs)]), -1, 1)
The network's output layer starts at zero, so step 0 of training is exactly the PID, and a zero-residual
"policy" (= the PID) is always one of the selection candidates. We switched to this after the PID became
tower-aware: it now carries internal state (filtered wind, integrators, commit flags) that a feed-forward
clone cannot infer from one noisy observation, so the DAgger clone below plateaued well under the PID.

Method (--mode dagger)
1. DAgger: clone the PID controller. Iteration 0 records PID rollouts; later iterations fly a mix of the
   learner and the PID (beta = share of PID actions) and label every visited state with the PID's action,
   so the clone also learns to recover from its own mistakes.
2. PPO (stable-baselines3) starts from the cloned actor. The critic warms up first with the actor frozen.
   Curriculum: stage 0 = milder wind/offset/mass, stage 1 = full domain randomisation (covers the Mission
   Lab sliders), stage 2 = full randomisation with the hard corners (strong wind + large offset) oversampled.
3. Model selection on validation seeds only (disjoint from PID tuning and from eval_landing's held-out
   seeds). The BC policy is a candidate too, so if PPO does not improve on it the BC policy is shipped and
   training_curves.json says so.

Both modes share the curriculum (stage 0 = milder wind/offset/mass, stage 1 = full domain randomisation,
stage 2 = full randomisation with hard corners and Mission-Lab-style slider settings oversampled).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ml.landing_env import OBS_DIM, BoosterLandingEnv, BoosterSim, make_scenario, run_episode
from ml.pid_controller import PIDLander
from ml.rl_policy import POLICY_PATH, RLLander

ART = Path(__file__).resolve().parent / "artifacts" / "landing"
HIDDEN = 256
VAL_SEED = 55_000
DAGGER_SEED = 61_000
REWARD_SCALE = 0.01          # keeps returns O(1) so value loss does not dominate global grad clipping
LOG_STD_INIT = -1.8          # initial exploration noise std ≈ 0.17 in normalised action units
RES_SCALE = 0.5             # residual mode: the network can move each action by at most ±0.5
RES_LOG_STD_INIT = -2.0
DAGGER_SCHEDULE = [(1.0, 400), (0.5, 200), (0.25, 200), (0.0, 200), (0.0, 200)]   # (beta, episodes)


def sample_options(rng: np.random.Generator, stage: int) -> dict:
    if stage == 0:
        return {"randomize": True, "wind": rng.uniform(-10, 10), "x_offset": rng.uniform(-40, 40),
                "mass_factor": rng.uniform(0.9, 1.2)}
    if stage == 1:
        return {"randomize": True}
    r = rng.random()
    if r < 0.45:
        return {"randomize": True}
    if r < 0.65:
        return hard_corner(rng)
    return lab_like(rng) if r < 0.8 else lab_edge(rng)


def lab_like(rng: np.random.Generator) -> dict:
    """What a judge sets in Mission Lab: three sliders, everything else nominal (continuous, not the eval grid)."""
    return {"wind": rng.uniform(-20, 20), "mass_factor": rng.uniform(0.8, 1.3), "x_offset": rng.uniform(-80, 80)}


def lab_edge(rng: np.random.Generator) -> dict:
    """Mission Lab with the wind slider near either end (where the PID misses most)."""
    return {**lab_like(rng), "wind": rng.choice([-1.0, 1.0]) * rng.uniform(15, 20)}


def hard_corner(rng: np.random.Generator) -> dict:
    return {"randomize": True, "wind": rng.choice([-1.0, 1.0]) * rng.uniform(12, 20),
            "x_offset": rng.choice([-1.0, 1.0]) * rng.uniform(50, 80)}


class CurriculumEnv(BoosterLandingEnv):
    def __init__(self):
        super().__init__()
        self.stage = 0
        self.cur_rng = np.random.default_rng(0)

    def set_stage(self, stage: int):
        self.stage = int(stage)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.cur_rng = np.random.default_rng(seed + 9_999)
        if options is None:
            options = sample_options(self.cur_rng, self.stage)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        return obs, r * REWARD_SCALE, term, trunc, info


class ResidualEnv(CurriculumEnv):
    """Observation = [obs, pid(obs)]; the agent's action is a correction added to the PID's action."""

    def __init__(self):
        super().__init__()
        from gymnasium import spaces
        self.observation_space = spaces.Box(-10.0, 10.0, (OBS_DIM + 4,), np.float32)
        self.pid = PIDLander()
        self.a0 = np.zeros(4)

    def _aug(self, obs):
        self.a0 = self.pid.act(obs)
        return np.concatenate([obs, self.a0]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.pid.reset()
        return self._aug(obs), info

    def step(self, action):
        a = np.clip(self.a0 + RES_SCALE * np.asarray(action, float), -1.0, 1.0)
        obs, r, term, trunc, info = super().step(a)
        return self._aug(obs), r, term, trunc, info


def validation_set() -> list[tuple[dict, int, str]]:
    r1, r2 = np.random.default_rng(VAL_SEED), np.random.default_rng(VAL_SEED + 1)
    r3 = np.random.default_rng(VAL_SEED + 2)
    full = [(make_scenario(r1), VAL_SEED + 10 + i, "full") for i in range(200)]
    hard = [(make_scenario(r2, hard_corner(r2)), VAL_SEED + 1_000 + i, "hard") for i in range(100)]
    lab = [(make_scenario(r3, lab_like(r3)), VAL_SEED + 2_000 + i, "lab") for i in range(150)]
    r4 = np.random.default_rng(VAL_SEED + 3)
    edge = [(make_scenario(r4, lab_edge(r4)), VAL_SEED + 3_000 + i, "edge") for i in range(200)]
    return full + hard + lab + edge


def _chunks(seq, n):
    k = max(1, len(seq) // n + (len(seq) % n > 0))
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def _val_job(job):
    weights, items = job
    return [(tag, run_episode(RLLander(weights=weights), sc, seed)["success"]) for sc, seed, tag in items]


def validate(pool, weights: dict, val) -> dict:
    res = [r for part in pool.map(_val_job, [(weights, c) for c in _chunks(val, 16)]) for r in part]
    return _val_summary(res)


def _val_summary(res) -> dict:
    out = {"val_success": round(float(np.mean([s for _, s in res])), 4)}
    for tag in ("full", "hard", "lab", "edge"):
        out[f"val_{tag}"] = round(float(np.mean([s for t, s in res if t == tag])), 4)
    return out


def _dagger_job(job):
    """Fly episodes with a beta-mix of PID and learner; label every state with the (shadow) PID action."""
    weights, beta, items, seed = job
    rng = np.random.default_rng(seed)
    learner = RLLander(weights=weights) if weights is not None else None
    X, Y, ok = [], [], []
    for sc, ep_seed in items:
        sim, pid = BoosterSim(), PIDLander()
        obs = sim.reset(np.random.default_rng(ep_seed), sc)
        while not sim.done:
            a_pid = pid.act(obs)
            X.append(obs)
            Y.append(a_pid)
            use_pid = learner is None or rng.random() < beta
            obs = sim.step(a_pid if use_pid else learner.act(obs))
        ok.append(sim.outcome == "caught")
    return np.array(X, np.float32), np.array(Y, np.float32), ok


def make_actor(in_dim: int = OBS_DIM):
    import torch.nn as nn
    policy_net = nn.Sequential(nn.Linear(in_dim, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh())
    return policy_net, nn.Linear(HIDDEN, 4)


def actor_weights(policy_net, action_net) -> dict:
    t = lambda p: p.detach().cpu().numpy().astype(np.float32)   # noqa: E731
    return {"W0": t(policy_net[0].weight), "b0": t(policy_net[0].bias), "W1": t(policy_net[2].weight),
            "b1": t(policy_net[2].bias), "W2": t(action_net.weight), "b2": t(action_net.bias)}


def train_bc(policy_net, action_net, X, Y, epochs: int, lr: float = 1e-3, batch: int = 1024) -> float:
    import torch
    params = list(policy_net.parameters()) + list(action_net.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        total = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = torch.mean((action_net(policy_net(Xt[idx])) - Yt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
    return total / len(Xt)


def run_dagger(pool, val, epochs: int) -> tuple[dict, list]:
    policy_net, action_net = make_actor()
    rng = np.random.default_rng(DAGGER_SEED)
    Xs, Ys, curve = [], [], []
    best = None
    for it, (beta, n_ep) in enumerate(DAGGER_SCHEDULE):
        t0 = time.perf_counter()
        items = [(make_scenario(rng, sample_options(rng, 2)), DAGGER_SEED + 1_000 * it + i) for i in range(n_ep)]
        weights = None if it == 0 else actor_weights(policy_net, action_net)
        parts = pool.map(_dagger_job, [(weights, beta, c, DAGGER_SEED + 77 * it + k)
                                       for k, c in enumerate(_chunks(items, 16))])
        Xs += [p[0] for p in parts]
        Ys += [p[1] for p in parts]
        fly_ok = float(np.mean([o for p in parts for o in p[2]]))
        loss = train_bc(policy_net, action_net, np.concatenate(Xs), np.concatenate(Ys), epochs)
        w = actor_weights(policy_net, action_net)
        v = validate(pool, w, val)
        row = {"iteration": it, "beta": beta, "episodes": n_ep, "samples": int(sum(len(x) for x in Xs)),
               "rollout_success": round(fly_ok, 3), "bc_mse": round(loss, 5), **v,
               "seconds": round(time.perf_counter() - t0, 1)}
        curve.append(row)
        print("dagger", row, flush=True)
        if best is None or v["val_success"] > best[0]["val_success"]:
            best = (v, w, it)
    return {"weights": best[1], "val": best[0], "iteration": best[2]}, curve


def run_ppo(bc_weights: dict | None, steps: int, eval_every: int, n_envs: int, pool, val, seed: int,
            lr: float = 1e-4):
    """bc_weights=None -> residual mode (ResidualEnv, zero-initialised output layer)."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    residual = bc_weights is None
    venv = make_vec_env(ResidualEnv if residual else CurriculumEnv, n_envs=n_envs, seed=seed)
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=2048, n_epochs=5, learning_rate=lr,
                clip_range=0.1, gamma=0.99, gae_lambda=0.95, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=0.02, seed=seed, device="cpu", verbose=0,
                policy_kwargs={"net_arch": {"pi": [HIDDEN, HIDDEN], "vf": [HIDDEN, HIDDEN]},
                               "activation_fn": torch.nn.Tanh,
                               "log_std_init": RES_LOG_STD_INIT if residual else LOG_STD_INIT})
    pol = model.policy
    with torch.no_grad():
        if residual:
            pol.action_net.weight.zero_()
            pol.action_net.bias.zero_()
        else:
            for i, layer in ((0, pol.mlp_extractor.policy_net[0]), (1, pol.mlp_extractor.policy_net[2]),
                             (2, pol.action_net)):
                layer.weight.copy_(torch.from_numpy(bc_weights[f"W{i}"]))
                layer.bias.copy_(torch.from_numpy(bc_weights[f"b{i}"]))
    extra = {"res_scale": np.array(RES_SCALE, np.float32)} if residual else {}
    actor_params = (list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
                    + [pol.log_std])
    warmup = max(eval_every, steps // 10)
    stages = [(0, 0), (warmup + (steps - warmup) // 6, 1), (warmup + (steps - warmup) // 3, 2)]

    class Hook(BaseCallback):
        def __init__(self):
            super().__init__()
            self.curve, self.ckpts, self.next_eval, self.stage, self.t0 = [], [], eval_every, -1, time.perf_counter()

        def _on_training_start(self):
            for p in actor_params:
                p.requires_grad_(False)
            self._set_stage(0)

        def _set_stage(self, s):
            if s != self.stage:
                self.stage = s
                self.training_env.env_method("set_stage", s)

        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n >= warmup and not actor_params[0].requires_grad:
                for p in actor_params:
                    p.requires_grad_(True)
            self._set_stage(max(s for start, s in stages if n >= start))
            if n >= self.next_eval:
                self.next_eval += eval_every
                w = {**actor_weights(pol.mlp_extractor.policy_net, pol.action_net), **extra}
                v = validate(pool, w, val)
                buf = list(self.model.ep_info_buffer)
                row = {"timesteps": n, "stage": self.stage, "actor_frozen": n < warmup, **v,
                       "ep_reward_mean": round(float(np.mean([e["r"] for e in buf])) / REWARD_SCALE, 1) if buf else None,
                       "ep_len_mean": round(float(np.mean([e["l"] for e in buf])), 1) if buf else None,
                       "log_std_mean": round(pol.log_std.mean().item(), 3),
                       "fps": round(n / (time.perf_counter() - self.t0))}
                self.curve.append(row)
                self.ckpts.append((v, w, n))
                print("ppo", row, flush=True)
            return True

    hook = Hook()
    model.learn(total_timesteps=steps, callback=hook)
    return hook.curve, hook.ckpts, {"warmup_actor_frozen_steps": warmup, "learning_rate": lr,
                                    "curriculum": [{"from_step": a, "stage": s} for a, s in stages],
                                    **({"res_scale": RES_SCALE, "log_std_init": RES_LOG_STD_INIT}
                                       if residual else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("residual", "dagger"), default="residual")
    ap.add_argument("--ppo-steps", type=int, default=1_500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=None, help="PPO learning rate (default 1.5e-4 residual, 1e-4 dagger)")
    ap.add_argument("--bc-epochs", type=int, default=15)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() - 1)))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    residual = args.mode == "residual"
    lr = args.lr or (1.5e-4 if residual else 1e-4)

    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    val = validation_set()
    dagger_curve = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = [r for part in pool.map(_pid_val_job, _chunks(val, 16)) for r in part]
        pid_val = _val_summary(res)
        print("pid validation", pid_val, flush=True)

        if residual:
            p, a = make_actor(OBS_DIM + 4)
            for layer in (a,):
                layer.weight.data.zero_()
                layer.bias.data.zero_()
            base = ("pid (zero residual)", pid_val,
                    {**actor_weights(p, a), "res_scale": np.array(RES_SCALE, np.float32)}, 0)
            ppo_curve, ckpts, ppo_cfg = run_ppo(None, args.ppo_steps, args.eval_every, args.n_envs,
                                                pool, val, args.seed, lr)
            ppo_name = "residual ppo"
        else:
            bc, dagger_curve = run_dagger(pool, val, args.bc_epochs)
            base = ("bc", bc["val"], bc["weights"], 0)
            ppo_curve, ckpts, ppo_cfg = run_ppo(bc["weights"], args.ppo_steps, args.eval_every, args.n_envs,
                                                pool, val, args.seed, lr)
            ppo_name = "bc+ppo"

    cands = [base] + [(ppo_name, v, w, n) for v, w, n in ckpts]
    src, v, w, n = max(cands, key=lambda c: c[1]["val_success"])      # first max wins ties (prefers the base)
    ppo_best = max((c for c in cands if c[0] == ppo_name), key=lambda c: c[1]["val_success"], default=None)
    if residual:
        note = ("Residual PPO improved validation success over the PID it corrects" if src == ppo_name else
                "Residual PPO did not beat the PID on validation; shipping the zero residual (= the PID)")
    else:
        note = ("PPO fine-tuning improved validation success over the cloned PID policy" if src == ppo_name else
                "PPO did not beat the behaviour-cloned policy on validation; shipping the BC policy "
                "(fallback per the plan)")
    selected = {"source": src, "ppo_timesteps": n, **v, "note": note}
    if ppo_best:
        selected["best_ppo_val_success"] = ppo_best[1]["val_success"]

    ART.mkdir(parents=True, exist_ok=True)
    in_dim = OBS_DIM + 4 if residual else OBS_DIM
    arch = f"{in_dim}-{HIDDEN}-{HIDDEN}-4 tanh MLP"
    meta = {"mode": args.mode, "arch": arch + (f", residual: a = clip(pid + {RES_SCALE} * net([obs, pid]))"
                                                 if residual else ", linear output clipped to [-1, 1]"), **selected}
    np.savez_compressed(POLICY_PATH, **w, meta=np.array(json.dumps(meta)))
    method = ("Residual policy learning: PPO (stable-baselines3) learns a bounded correction on top of the tuned "
              "PID, output layer zero-initialised so training starts at the PID; curriculum + domain "
              "randomisation; selection on validation seeds" if residual else
              "DAgger warm start from PID, then PPO (stable-baselines3) with curriculum + domain "
              "randomisation; selection on validation seeds")
    curves = {"method": method, "mode": args.mode,
              "config": {**vars(args), "lr": lr, "hidden": HIDDEN, "reward_scale": REWARD_SCALE,
                         **({} if residual else {"log_std_init": LOG_STD_INIT, "dagger_schedule": DAGGER_SCHEDULE}),
                         "validation": "200 fully randomised + 100 hard-corner + 150 Mission-Lab-style + 200 strong-wind "
                                       "Mission-Lab scenarios, "
                                       f"seeds {VAL_SEED}+", **ppo_cfg},
              "pid_validation": pid_val, "dagger": dagger_curve, "ppo": ppo_curve, "selected": selected,
              "wall_s": round(time.perf_counter() - t0, 1)}
    (ART / "training_curves.json").write_text(json.dumps(curves, indent=1))
    print("selected", selected)
    print(f"wrote {POLICY_PATH.name} ({POLICY_PATH.stat().st_size // 1024} KB) and training_curves.json "
          f"in {curves['wall_s']} s")


def _pid_val_job(items):
    return [(tag, run_episode(PIDLander(), sc, seed)["success"]) for sc, seed, tag in items]


if __name__ == "__main__":
    main()
