"""Rollout collection and Generalized Advantage Estimation (GAE)."""
import numpy as np
import torch


def collect_rollout(env, agent, obs, global_step, n_steps=2048):
    """Run the current policy for `n_steps` and return a buffer of tensors.

    Also returns the list of (global_step, episode_return) for every episode
    that finished during the rollout (raw, un-normalized returns).
    """
    obs_b, act_b, logp_b, rew_b, done_b, val_b, curve = [], [], [], [], [], [], []
    for _ in range(n_steps):
        with torch.no_grad():
            action, log_prob, _, value = agent.get_action_and_value(
                torch.as_tensor(obs, dtype=torch.float32))
        obs_b.append(obs); act_b.append(action); logp_b.append(log_prob); val_b.append(value)

        obs, r, terminated, truncated, info = env.step(action.numpy())
        rew_b.append(r); done_b.append(terminated or truncated)
        global_step += 1
        if terminated or truncated:
            curve.append((global_step, float(info["episode"]["r"])))
            obs, _ = env.reset()

    buffer = {
        "obs": torch.as_tensor(np.array(obs_b), dtype=torch.float32),
        "actions": torch.stack(act_b),
        "log_probs": torch.stack(logp_b),
        "values": torch.stack(val_b),
        "rewards": torch.as_tensor(rew_b, dtype=torch.float32),
        "dones": torch.as_tensor(done_b, dtype=torch.float32),
    }
    return buffer, obs, curve, global_step


def gae(rewards, values, last_value, dones, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation. Returns (advantages, value targets)."""
    next_values = torch.cat([values[1:], last_value.view(1)])
    delta = rewards + gamma * (1 - dones) * next_values - values
    adv = torch.zeros(len(values))
    a = 0.0
    for t in reversed(range(len(values))):
        a = delta[t] + gamma * lam * (1 - dones[t]) * a
        adv[t] = a
    return adv, adv + values
