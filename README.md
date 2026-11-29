# PPO from scratch on MuJoCo Hopper

My own PyTorch implementation of Proximal Policy Optimization (PPO), trained on the
`Hopper-v5` locomotion task from Gymnasium/MuJoCo.

![Trained Hopper](assets/hopper.gif)

## Highlights
- PPO with the clipped surrogate objective and Generalized Advantage Estimation (GAE)
- Gaussian policy for continuous actions (3 joint torques), separate actor and critic MLPs (2×64, tanh), state-independent log-std
- Observation and reward normalization, gradient clipping, per-minibatch advantage normalization
- Trained for 1M environment steps per seed on a laptop CPU, 3 seeds

## Results
![Learning curve](assets/learning_curve.png)

*Training curve: mean return of the last 10 episodes of the stochastic policy, mean ± std over 3 seeds.*

Deterministic evaluation (policy mean, 20 episodes per seed, unseen reset seeds):

| Seed | Mean episode return |
|---|---|
| 0 | 3636 ± 8 |
| 1 | 3175 ± 8 |
| 2 | 3245 ± 5 |
| **All seeds** | **3352 ± 203** (std across seeds) |

| | |
|---|---|
| Training steps | 1M per seed |
| Training time | ~25–30 min per seed on a laptop CPU |

The deterministic score is higher than the training curve because evaluation plays the
policy mean, without exploration noise.

## Usage
Tested with Python 3.14 (3.11+ should work).

```bash
pip install -r requirements.txt

# quick smoke test (~1 min)
python -m ppo.train --seeds 0 --total-steps 20000 --out checkpoints_test

# full training (3 seeds, 1M steps each) -> checkpoints/ and assets/learning_curve.png
python -m ppo.train --config configs/hopper.yaml

# evaluate a trained agent and record the GIF
python evaluate.py --checkpoint checkpoints/hopper_seed0.pt
```

Trained checkpoints for the three seeds are included in `checkpoints/` (they are small,
and they store the observation-normalization statistics), so `evaluate.py` works right
after cloning.

## Code structure
```
ppo/agent.py      actor / critic networks, Gaussian policy
ppo/buffer.py     rollout collection + GAE
ppo/train.py      PPO update and training loop
ppo/utils.py      env wrappers, checkpoint I/O, plotting
evaluate.py       evaluation + GIF/MP4 recording
configs/          hyperparameters
```

## What I learned
- Implementing PPO piece by piece (rollout buffer, GAE, clipped objective) and checking each
  part separately (shapes, NaNs, advantage statistics) made debugging much easier than
  writing the whole loop at once.
- The training curve is noisy and can drop temporarily, even late in training.
- Evaluating the deterministic policy gives a clearer picture of the final performance than
  the training returns.
- Variance across seeds is significant (≈3200 to ≈3600), so reporting several seeds matters.
- Logging must use the raw episode returns: with reward normalization, summing the rewards
  the agent receives gives meaningless numbers.

## Next steps
- Handle time-limit truncation properly by bootstrapping with V(s') instead of treating it
  as a terminal state.
- Linear learning-rate decay to reduce the late-training drops.
- Domain randomization (mass, friction, sensor noise) to test robustness.
- Walker2d / Ant, then legged robots in Isaac Lab.
