"""PPO training loop.

Usage:
    python -m ppo.train --config configs/hopper.yaml
    python -m ppo.train --config configs/hopper.yaml --seeds 0 --total-steps 100000   # quick test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from ppo.agent import Agent
from ppo.buffer import collect_rollout, gae
from ppo.utils import make_train_env, plot_learning_curve, save_checkpoint


def ppo_update(agent, opt, buffer, adv, returns, epochs=10, minibatch=64, clip=0.2,
               c_v=0.5, c_ent=0.0, max_grad_norm=0.5):
    S, A, LP = buffer["obs"], buffer["actions"], buffer["log_probs"]
    n = len(S)
    for _ in range(epochs):
        for idx in np.array_split(np.random.permutation(n), n // minibatch):
            idx = torch.as_tensor(idx)
            _, log_prob, entropy, value = agent.get_action_and_value(S[idx], A[idx])
            adv_mb = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)

            ratio = torch.exp(log_prob - LP[idx])
            loss_pi = -torch.min(ratio * adv_mb, torch.clip(ratio, 1 - clip, 1 + clip) * adv_mb).mean()
            loss_v = F.mse_loss(value, returns[idx])
            loss = loss_pi + c_v * loss_v - c_ent * entropy.mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            opt.step()


def train(cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_train_env(cfg["env_id"], cfg["gamma"])
    agent = Agent(env.observation_space.shape[0], env.action_space.shape[0])
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1e-5)
    update_kw = {k: cfg[k] for k in ("epochs", "minibatch", "clip", "c_v", "c_ent", "max_grad_norm")}

    curve, global_step = [], 0
    obs, _ = env.reset(seed=seed)
    while global_step < cfg["total_steps"]:
        buffer, obs, new_eps, global_step = collect_rollout(env, agent, obs, global_step, cfg["n_steps"])
        curve += new_eps

        with torch.no_grad():
            last_value = agent.value(torch.as_tensor(obs, dtype=torch.float32))
        adv, returns = gae(buffer["rewards"], buffer["values"], last_value, buffer["dones"],
                           cfg["gamma"], cfg["lam"])
        ppo_update(agent, opt, buffer, adv, returns, **update_kw)

        if curve:
            recent = np.mean([g for _, g in curve[-10:]])
            print(f"[seed {seed}] step {global_step:>8} | mean return (last 10 ep.) {recent:7.1f}")

    obs_rms = env.get_wrapper_attr("obs_rms")
    env.close()
    return agent, obs_rms, curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/hopper.yaml")
    p.add_argument("--seeds", type=int, nargs="+", help="override the seeds in the config")
    p.add_argument("--total-steps", type=int, help="override total_steps in the config")
    p.add_argument("--out", default="checkpoints")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.total_steps is not None:
        cfg["total_steps"] = args.total_steps
    out = Path(args.out); out.mkdir(exist_ok=True)

    curves = {}
    for seed in cfg["seeds"]:
        t0 = time.time()
        agent, obs_rms, curve = train(cfg, seed)
        save_checkpoint(out / f"hopper_seed{seed}.pt", agent, obs_rms, cfg)
        curves[seed] = curve
        print(f"seed {seed} done in {time.time() - t0:.0f} s")

    with open(out / "curves.json", "w") as f:
        json.dump({str(s): c for s, c in curves.items()}, f)
    Path("assets").mkdir(exist_ok=True)
    plot_learning_curve(list(curves.values()), cfg["total_steps"], "assets/learning_curve.png",
                        title=f"{cfg['env_id']} — PPO, {len(curves)} seeds, {cfg['total_steps']:,} steps")
    print("saved checkpoints to", out, "and assets/learning_curve.png")


if __name__ == "__main__":
    main()
