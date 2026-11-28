"""Evaluate a trained PPO agent and record a GIF / MP4 of it.

Usage:
    python evaluate.py --checkpoint checkpoints/hopper_seed0.pt
    python evaluate.py --checkpoint checkpoints/hopper_seed0.pt --episodes 20 --gif assets/hopper.gif
"""
import argparse
from pathlib import Path

import numpy as np

from ppo.utils import load_checkpoint, make_eval_env


def evaluate(agent, obs_rms, env_id, n_episodes=20, seed=10_000):
    env = make_eval_env(env_id, obs_rms)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, G = False, 0.0
        while not done:
            obs, r, terminated, truncated, _ = env.step(agent.act(obs))
            G += r
            done = terminated or truncated
        returns.append(G)
    env.close()
    return np.array(returns)


def record(agent, obs_rms, env_id, seed=123, max_steps=1000, width=640, height=480):
    env = make_eval_env(env_id, obs_rms, render_mode="rgb_array", camera_name="track",
                        width=width, height=height)
    frames, (obs, _) = [], env.reset(seed=seed)
    for _ in range(max_steps):
        frames.append(env.render())
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        if terminated or truncated:
            break
    env.close()
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--gif", default="assets/hopper.gif", help="'' to skip")
    p.add_argument("--mp4", default="", help="optional path to also save an MP4")
    args = p.parse_args()

    agent, obs_rms, cfg = load_checkpoint(args.checkpoint)
    env_id = cfg.get("env_id", "Hopper-v5")

    returns = evaluate(agent, obs_rms, env_id, args.episodes)
    print(f"{env_id}: mean return {returns.mean():.1f} ± {returns.std():.1f} over {len(returns)} episodes")

    if args.gif or args.mp4:
        frames = record(agent, obs_rms, env_id)
        if args.gif:
            from PIL import Image
            # every 4th frame (Hopper renders at 125 fps) and half resolution keeps the GIF small
            imgs = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames[::4]]
            Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
            imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=32, loop=0)
            print("saved", args.gif)
        if args.mp4:
            import imageio_ffmpeg
            import mediapy as media
            media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
            media.write_video(args.mp4, frames, fps=125)
            print("saved", args.mp4)


if __name__ == "__main__":
    main()
