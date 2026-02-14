"""
Model Evaluation Benchmark Suite

Standardized evaluation for ProtoCar RL models.
Provides reproducible metrics for model comparison and CI/CD deployment decisions.
"""
import argparse
import json
import numpy as np
from pathlib import Path
import time
from typing import Dict, List, Tuple
from stable_baselines3 import PPO
from vehicle_env import ProtoCarsVehicleEnv


class ModelEvaluator:
    """
    Evaluates RL models on standardized benchmark scenarios.

    Metrics tracked:
    - Success rate (% episodes reaching target < 5m)
    - Average reward per episode
    - Average steps per episode
    - Average final distance to target
    - Percentiles (p10, p50, p90) for all metrics
    """

    def __init__(self, model_path: str, vehicle_config: str = None, verbose: int = 1):
        """
        Initialize evaluator.

        Args:
            model_path: Path to trained PPO model (.zip)
            vehicle_config: Optional vehicle configuration name
            verbose: Verbosity level (0=quiet, 1=progress, 2=detailed)
        """
        self.model_path = model_path
        self.vehicle_config = vehicle_config
        self.verbose = verbose

        # Load model
        if self.verbose > 0:
            print(f"Loading model: {model_path}")
        self.model = PPO.load(model_path)

    def evaluate(self, n_episodes: int = 100, seed: int = 42, max_steps: int = 1000) -> Dict:
        """
        Evaluate model on benchmark scenarios.

        Args:
            n_episodes: Number of test episodes
            seed: Random seed for reproducibility
            max_steps: Maximum steps per episode

        Returns:
            Dictionary with evaluation metrics
        """
        if self.verbose > 0:
            print(f"\nEvaluating model on {n_episodes} episodes...")
            print(f"Seed: {seed}, Max steps: {max_steps}")

        # Create environment with fixed seed
        env = ProtoCarsVehicleEnv(seed=seed, max_steps=max_steps, vehicle_config=self.vehicle_config)

        # Track metrics
        episode_rewards = []
        episode_lengths = []
        final_distances = []
        success_count = 0

        start_time = time.time()

        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed + ep)
            done = False
            episode_reward = 0
            steps = 0

            while not done:
                action, _states = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                episode_reward += reward
                steps += 1

            # Record metrics
            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)
            final_dist = info.get("target_distance", float('inf'))
            final_distances.append(final_dist)

            # Check success (target reached)
            if final_dist < 5.0:
                success_count += 1

            if self.verbose == 2:
                print(f"  Episode {ep+1}/{n_episodes}: "
                      f"reward={episode_reward:.2f}, "
                      f"steps={steps}, "
                      f"dist={final_dist:.2f}m, "
                      f"success={final_dist < 5.0}")
            elif self.verbose == 1 and (ep + 1) % 10 == 0:
                print(f"  Progress: {ep+1}/{n_episodes} episodes")

        env.close()

        elapsed_time = time.time() - start_time

        # Compute statistics
        success_rate = success_count / n_episodes

        results = {
            "model_path": self.model_path,
            "n_episodes": n_episodes,
            "seed": seed,
            "evaluation_time_seconds": elapsed_time,
            "metrics": {
                "success_rate": success_rate,
                "success_count": success_count,
                "reward": {
                    "mean": float(np.mean(episode_rewards)),
                    "std": float(np.std(episode_rewards)),
                    "min": float(np.min(episode_rewards)),
                    "max": float(np.max(episode_rewards)),
                    "p10": float(np.percentile(episode_rewards, 10)),
                    "p50": float(np.percentile(episode_rewards, 50)),
                    "p90": float(np.percentile(episode_rewards, 90)),
                },
                "episode_length": {
                    "mean": float(np.mean(episode_lengths)),
                    "std": float(np.std(episode_lengths)),
                    "min": float(np.min(episode_lengths)),
                    "max": float(np.max(episode_lengths)),
                    "p10": float(np.percentile(episode_lengths, 10)),
                    "p50": float(np.percentile(episode_lengths, 50)),
                    "p90": float(np.percentile(episode_lengths, 90)),
                },
                "final_distance": {
                    "mean": float(np.mean(final_distances)),
                    "std": float(np.std(final_distances)),
                    "min": float(np.min(final_distances)),
                    "max": float(np.max(final_distances)),
                    "p10": float(np.percentile(final_distances, 10)),
                    "p50": float(np.percentile(final_distances, 50)),
                    "p90": float(np.percentile(final_distances, 90)),
                },
            },
        }

        if self.verbose > 0:
            self.print_results(results)

        return results

    def print_results(self, results: Dict):
        """Print evaluation results in human-readable format."""
        print("\n" + "="*60)
        print("Evaluation Results")
        print("="*60)
        metrics = results["metrics"]
        print(f"Episodes: {results['n_episodes']}")
        print(f"Evaluation time: {results['evaluation_time_seconds']:.2f}s")
        print()
        print(f"Success Rate: {metrics['success_rate']*100:.1f}% "
              f"({metrics['success_count']}/{results['n_episodes']} episodes)")
        print()
        print(f"Reward:         {metrics['reward']['mean']:8.2f} ± {metrics['reward']['std']:.2f} "
              f"(min: {metrics['reward']['min']:.2f}, max: {metrics['reward']['max']:.2f})")
        print(f"  Percentiles:  p10={metrics['reward']['p10']:.2f}, "
              f"p50={metrics['reward']['p50']:.2f}, "
              f"p90={metrics['reward']['p90']:.2f}")
        print()
        print(f"Episode Length: {metrics['episode_length']['mean']:8.1f} ± {metrics['episode_length']['std']:.1f} steps "
              f"(min: {metrics['episode_length']['min']:.0f}, max: {metrics['episode_length']['max']:.0f})")
        print(f"  Percentiles:  p10={metrics['episode_length']['p10']:.1f}, "
              f"p50={metrics['episode_length']['p50']:.1f}, "
              f"p90={metrics['episode_length']['p90']:.1f}")
        print()
        print(f"Final Distance: {metrics['final_distance']['mean']:8.2f}m ± {metrics['final_distance']['std']:.2f}m "
              f"(min: {metrics['final_distance']['min']:.2f}m, max: {metrics['final_distance']['max']:.2f}m)")
        print(f"  Percentiles:  p10={metrics['final_distance']['p10']:.2f}m, "
              f"p50={metrics['final_distance']['p50']:.2f}m, "
              f"p90={metrics['final_distance']['p90']:.2f}m")
        print("="*60 + "\n")


def compare_models(new_results: Dict, baseline_results: Dict) -> Tuple[bool, str]:
    """
    Compare two model evaluation results.

    Args:
        new_results: Evaluation results for new model
        baseline_results: Evaluation results for baseline model

    Returns:
        Tuple of (is_better, summary_message)
    """
    new_metrics = new_results["metrics"]
    baseline_metrics = baseline_results["metrics"]

    # Comparison criteria
    new_success = new_metrics["success_rate"]
    baseline_success = baseline_metrics["success_rate"]

    new_reward = new_metrics["reward"]["mean"]
    baseline_reward = baseline_metrics["reward"]["mean"]

    # Decision: new model is better if success rate AND average reward are better or equal
    is_better = (new_success >= baseline_success) and (new_reward >= baseline_reward)

    # Create summary message
    summary = []
    summary.append("Model Comparison:")
    summary.append("-" * 60)
    summary.append(f"Success Rate:   {baseline_success*100:6.1f}% → {new_success*100:6.1f}%  "
                  f"({'✓ Better' if new_success >= baseline_success else '✗ Worse'})")
    summary.append(f"Avg Reward:     {baseline_reward:8.2f} → {new_reward:8.2f}  "
                  f"({'✓ Better' if new_reward >= baseline_reward else '✗ Worse'})")
    summary.append("-" * 60)
    summary.append(f"Decision: {'✓ DEPLOY' if is_better else '✗ DO NOT DEPLOY'}")

    return is_better, "\n".join(summary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ProtoCar RL model")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained PPO model (.zip)")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Number of evaluation episodes (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Maximum steps per episode (default: 1000)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for JSON results (default: same directory as model)")
    parser.add_argument("--vehicle-config", type=str, default=None,
                        help="Vehicle configuration name (default: None)")
    parser.add_argument("--baseline", type=str, default=None,
                        help="Baseline model for comparison (optional)")
    parser.add_argument("--verbose", type=int, default=1,
                        help="Verbosity level: 0=quiet, 1=progress, 2=detailed (default: 1)")

    args = parser.parse_args()

    # Evaluate model
    evaluator = ModelEvaluator(args.model, vehicle_config=args.vehicle_config, verbose=args.verbose)
    results = evaluator.evaluate(n_episodes=args.episodes, seed=args.seed, max_steps=args.max_steps)

    # Save results
    if args.output is None:
        model_path = Path(args.model)
        output_path = model_path.parent / "evaluation.json"
    else:
        output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {output_path}")

    # Compare with baseline if provided
    if args.baseline:
        print(f"\nLoading baseline model: {args.baseline}")
        baseline_evaluator = ModelEvaluator(args.baseline, vehicle_config=args.vehicle_config, verbose=0)
        baseline_results = baseline_evaluator.evaluate(n_episodes=args.episodes, seed=args.seed, max_steps=args.max_steps)

        is_better, summary = compare_models(results, baseline_results)
        print("\n" + summary)

        # Exit with code 0 if better, 1 if worse (for CI/CD)
        return 0 if is_better else 1

    return 0


if __name__ == "__main__":
    exit(main())
