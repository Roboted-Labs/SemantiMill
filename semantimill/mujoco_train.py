"""Optional Stable-Baselines3 PPO trainer for the Gymnasium simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .mujoco_gym import SO101ShapeSortingEnv


def _evaluate(
    model: Any,
    *,
    scene_path: Path,
    trial_paths: list[Path],
    episodes: int,
    seed: int,
    max_episode_steps: int,
    jitter_mm: float,
) -> list[dict[str, Any]]:
    env = SO101ShapeSortingEnv(
        scene_path=scene_path,
        trial_paths=trial_paths,
        max_episode_steps=max_episode_steps,
        jitter_mm=jitter_mm,
    )
    results = []
    try:
        for index in range(episodes):
            observation, reset_info = env.reset(
                seed=seed + index,
                options={"trial_index": index % len(trial_paths)},
            )
            total_reward = 0.0
            terminated = truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
            results.append(
                {
                    "seed": seed + index,
                    "task_id": reset_info["task_id"],
                    "steps": info.get("step"),
                    "total_reward": total_reward,
                    "success": info.get("success", False),
                    "evaluation": info.get("evaluation"),
                    "fault": info.get("fault"),
                }
            )
    finally:
        env.close()
    return results


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train and evaluate PPO in SemantiMill's optional SO-101 MuJoCo task."
    )
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument(
        "--trial",
        type=Path,
        action="append",
        default=None,
        help="training trial JSON (repeat to mix fixtures; defaults to the triangle fixture)",
    )
    parser.add_argument("--timesteps", type=int, default=10000, help="PPO environment steps")
    parser.add_argument("--episodes", type=int, default=20, help="seeded evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=60, help="Cartesian commands per episode")
    parser.add_argument("--jitter-mm", type=float, default=1.0, help="maximum start jitter per axis")
    parser.add_argument("--seed", type=int, default=0, help="training and evaluation seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "outputs" / "ppo_shape_sorting",
        help="local output prefix (model .zip and evaluation .json)",
    )
    args = parser.parse_args(argv)
    if args.timesteps < 1 or args.timesteps > 100_000_000:
        parser.error("--timesteps must be between 1 and 100000000")
    if args.episodes < 1 or args.episodes > 10000:
        parser.error("--episodes must be between 1 and 10000")
    if args.max_steps < 1 or args.max_steps > 1000:
        parser.error("--max-steps must be between 1 and 1000")
    trial_paths = args.trial or [root / "examples" / "shape_sorting_trial.json"]
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        parser.error(
            "Stable-Baselines3 is optional; install requirements-training.txt "
            f"in the MuJoCo environment ({exc})"
        )

    env = SO101ShapeSortingEnv(
        scene_path=args.scene,
        trial_paths=trial_paths,
        max_episode_steps=args.max_steps,
        jitter_mm=args.jitter_mm,
    )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            verbose=1,
            n_steps=256,
            batch_size=64,
            learning_rate=3.0e-4,
            device="auto",
        )
        model.learn(total_timesteps=args.timesteps)
    finally:
        env.close()

    output_prefix = args.output.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    model_path = Path(str(output_prefix) + ".zip")
    model.save(str(output_prefix))
    evaluation = _evaluate(
        model,
        scene_path=args.scene,
        trial_paths=trial_paths,
        episodes=args.episodes,
        seed=args.seed + 1_000_000,
        max_episode_steps=args.max_steps,
        jitter_mm=args.jitter_mm,
    )
    evaluation_path = Path(str(output_prefix) + ".eval.json")
    report = {
        "evidence": "PPO policy evaluated in MuJoCo with privileged simulator-state observations",
        "physical_robot_used": False,
        "training_timesteps_requested": args.timesteps,
        "training_timesteps_actual": int(model.num_timesteps),
        "evaluation_episodes": len(evaluation),
        "evaluation_successes": sum(bool(item["success"]) for item in evaluation),
        "evaluation_success_rate": sum(bool(item["success"]) for item in evaluation) / len(evaluation),
        "trial_paths": [str(path.expanduser().resolve()) for path in trial_paths],
        "model_path": str(model_path),
        "evaluation": evaluation,
    }
    evaluation_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
