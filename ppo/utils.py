"""Environment construction, checkpoint I/O and plotting helpers."""
import gymnasium as gym
import numpy as np
import torch

from ppo.agent import Agent


def make_train_env(env_id, gamma=0.99):
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)  # raw returns, before reward normalization
    env = gym.wrappers.ClipAction(env)
    env = gym.wrappers.NormalizeObservation(env)
    env = gym.wrappers.NormalizeReward(env, gamma=gamma)
    return env


def make_eval_env(env_id, obs_rms, **make_kwargs):
    """Environment with observation normalization frozen to the training statistics."""
    env = gym.wrappers.NormalizeObservation(gym.make(env_id, **make_kwargs))
    env.obs_rms = obs_rms
    env.update_running_mean = False
    return env


def save_checkpoint(path, agent, obs_rms, config):
    torch.save({
        "state_dict": agent.state_dict(),
        "obs_mean": np.asarray(obs_rms.mean),
        "obs_var": np.asarray(obs_rms.var),
        "obs_count": float(obs_rms.count),
        "config": config,
    }, path)


def load_checkpoint(path):
    ckpt = torch.load(path, weights_only=False)
    sd = ckpt["state_dict"]
    obs_dim, act_dim = sd["actor.0.weight"].shape[1], sd["log_std"].shape[0]
    agent = Agent(obs_dim, act_dim)
    agent.load_state_dict(sd)
    agent.eval()

    obs_rms = gym.wrappers.utils.RunningMeanStd(shape=(obs_dim,))
    obs_rms.mean, obs_rms.var, obs_rms.count = ckpt["obs_mean"], ckpt["obs_var"], ckpt["obs_count"]
    return agent, obs_rms, ckpt.get("config", {})


def on_grid(curve, grid, window=10):
    """Mean return of the last `window` episodes finished by each grid step."""
    steps = np.array([t for t, _ in curve])
    rets = np.array([g for _, g in curve])
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(steps, g, side="right")
        if k > 0:
            out[i] = rets[max(0, k - window):k].mean()
    return out


def plot_learning_curve(curves, total_steps, path, title=""):
    """curves: list of [(step, return), ...], one per seed. Plots mean ± std."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.linspace(total_steps / 50, total_steps, 50)
    Y = np.array([on_grid(c, grid) for c in curves])
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(grid, m, label=f"PPO (mean ± std, {len(curves)} seeds)")
    ax.fill_between(grid, m - s, m + s, alpha=0.2)
    ax.set_xlabel("environment steps"); ax.set_ylabel("episode return")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
