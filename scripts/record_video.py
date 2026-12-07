#!/usr/bin/env python3
"""Headless video recorder for trained (or zero/random) policies — ideal for Google Colab.

Unlike `uv run play`, this script records a fixed number of frames offscreen
(MUJOCO_GL=egl) and exits immediately without starting an interactive viewer.

Usage:
    MUJOCO_GL=egl uv run python scripts/record_video.py Mjlab-HeadstandSpin-Flat-XgoDuck
    MUJOCO_GL=egl uv run python scripts/record_video.py Mjlab-HeadstandSpin-Flat-XgoDuck \
        --checkpoint-file logs/rsl_rl/xgoduck_headstand_spin/<run>/model_500.pt \
        --video-length 400
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab_microduck.play_hook import find_latest_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a headless MP4 video of a policy.")
    parser.add_argument("task", help="Registered mjlab task ID, e.g. Mjlab-HeadstandSpin-Flat-XgoDuck")
    parser.add_argument("--checkpoint-file", type=str, default=None, help="Path to model_XXXX.pt (defaults to latest)")
    parser.add_argument("--agent", choices=("trained", "zero", "random"), default="trained")
    parser.add_argument("--video-length", type=int, default=400, help="Number of policy steps (50 Hz -> 400 = 8 s)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for MP4 output")
    parser.add_argument("--device", type=str, default=None, help="cuda:0 or cpu (auto-detected if omitted)")
    args = parser.parse_args()

    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.width = args.width
    env_cfg.viewer.height = args.height

    resume_path: Path | None = None
    if args.agent == "trained":
        if args.checkpoint_file:
            resume_path = Path(args.checkpoint_file)
        else:
            log_root = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
            resume_path = find_latest_checkpoint(log_root)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        print(f"[INFO] Loading checkpoint: {resume_path}")

    if args.output_dir:
        video_folder = Path(args.output_dir)
    elif resume_path is not None:
        video_folder = resume_path.parent / "videos" / "play"
    else:
        video_folder = Path("logs") / "rsl_rl" / agent_cfg.experiment_name / "videos" / args.agent

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    env = VideoRecorder(
        env,
        video_folder=video_folder,
        step_trigger=lambda step: step == 0,
        video_length=args.video_length,
        disable_logger=True,
    )
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args.agent == "trained":
        runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
        runner = runner_cls(vec_env, asdict(agent_cfg), device=device)
        runner.load(str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
    elif args.agent == "zero":
        action_shape = vec_env.unwrapped.action_space.shape
        policy = lambda obs: torch.zeros(action_shape, device=device)  # noqa: E731
    else:
        action_shape = vec_env.unwrapped.action_space.shape
        policy = lambda obs: 2.0 * torch.rand(action_shape, device=device) - 1.0  # noqa: E731

    obs = vec_env.get_observations()
    with torch.inference_mode():
        for _ in range(args.video_length + 1):
            actions = policy(obs)
            obs, _, _, _ = vec_env.step(actions)

    vec_env.close()

    mp4s = sorted(video_folder.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if mp4s:
        print(f"[INFO] Video saved: {mp4s[-1]}")
    else:
        print(f"[WARN] No MP4 found in {video_folder}")


if __name__ == "__main__":
    main()
