"""Actor-critic networks with a Gaussian policy for continuous actions."""
import torch
import torch.nn as nn


def mlp(n_in, n_out, width=64, depth=2, act=nn.Tanh):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """Separate actor and critic MLPs; state-independent log standard deviation."""

    def __init__(self, obs_dim, act_dim, width=64, depth=2):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, width, depth)
        self.critic = mlp(obs_dim, 1, width, depth)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        mu = self.actor(obs)
        std = self.log_std.exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.value(obs)

    def act(self, obs):
        """Deterministic action (mean of the policy), used for evaluation."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            mu = self.actor(obs_t)
        return torch.clip(mu, -1, 1).numpy()
