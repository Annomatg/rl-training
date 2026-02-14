"""
Batch Reward Optimization Script

Runs multiple training experiments automatically using Bayesian Optimization.
No manual intervention required - perfect for overnight runs.

Usage:
    python run_batch_optimization.py --experiments 10

Results saved to experiments.json
Best parameters automatically generated to RewardCalculator.cs at the end
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, List, Any, Optional

from reward_optimizer import (
    RewardCodeGenerator,
    ExperimentTracker,
    BayesianOptimizer,
    load_reward_config
)
from run_experiment import run_experiment
from path_utils import PathConfig


def print_header(text: str) -> None:
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")


def print_progress(current: int, total: int, success_rate: float) -> None:
    """Print progress bar"""
    percent = (current / total) * 100
    filled = int(percent / 2)
    bar = "[" + "#" * filled + "-" * (50 - filled) + "]"
    print(f"\nProgress: {bar} {percent:.0f}% ({current}/{total})")
    print(f"Current best: {success_rate:.1%}")


def run_batch_optimization(n_experiments: int = 10, train_steps: int = 200000, test_episodes: int = 100) -> None:
    """
    Run N experiments automatically using Bayesian Optimization

    Args:
        n_experiments: Number of experiments to run
        train_steps: Training steps per experiment
        test_episodes: Test episodes per experiment
    """

    print_header("BATCH REWARD OPTIMIZATION")
    print(f"Starting automated optimization run")
    print(f"Experiments to run: {n_experiments}")
    print(f"Training steps: {train_steps:,}")
    print(f"Test episodes: {test_episodes}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load configuration
    params, ranges = load_reward_config()

    # Initialize tracker and optimizer
    tracker = ExperimentTracker()
    optimizer = BayesianOptimizer(ranges)

    # Get starting experiment number
    start_exp = len(tracker.get_history()) + 1

    print(f"\nPrevious experiments: {start_exp - 1}")
    best = tracker.get_best()
    if best:
        print(f"Current best: Experiment #{best['id']} with {best['results']['success_rate']:.1%} success")
    else:
        print("No previous experiments found")

    # Run experiments
    results_summary = []

    for i in range(n_experiments):
        exp_num = start_exp + i

        print_header(f"EXPERIMENT #{exp_num} ({i+1}/{n_experiments})")

        # Get next parameters from Bayesian Optimization
        history = tracker.get_history()
        suggested_params = optimizer.suggest_next_params(history)

        print("Suggested parameters:")
        for name, value in suggested_params.items():
            print(f"  {name}: {value:.4f}")

        try:
            # Run experiment
            results = run_experiment(
                suggested_params,
                train_steps=train_steps,
                test_episodes=test_episodes
            )

            # Save to database with timestamped model path
            exp_id = tracker.add_experiment(
                suggested_params,
                results,
                results.get('model_path', 'models/ppo_vehicle_final.zip')
            )

            # Store summary
            results_summary.append({
                'id': exp_id,
                'success_rate': results['success_rate'],
                'avg_reward': results['avg_reward'],
                'params': suggested_params
            })

            # Show progress
            best = tracker.get_best()
            print_progress(i + 1, n_experiments, best['results']['success_rate'])

            print(f"\n[SUCCESS] Experiment #{exp_id} completed")
            print(f"  Success rate: {results['success_rate']:.1%}")
            print(f"  Avg reward: {results['avg_reward']:.2f}")

        except Exception as e:
            print(f"\n[ERROR] Experiment #{exp_num} failed: {e}")
            print("Continuing with next experiment...")
            continue

    # Final report
    print_header("OPTIMIZATION COMPLETE")

    best = tracker.get_best()
    if best:
        print(f"Best Experiment: #{best['id']}")
        print(f"Success Rate: {best['results']['success_rate']:.1%}")
        print(f"Avg Reward: {best['results']['avg_reward']:.2f}")
        print(f"Avg Length: {best['results']['avg_length']:.1f} steps")

        print("\nBest Parameters:")
        for name, value in best['parameters'].items():
            print(f"  {name}: {value:.4f}")

        # Generate RewardCalculator.cs with best parameters
        print("\n[GENERATING] RewardCalculator.cs with best parameters...")

        paths = PathConfig.get_instance()
        reward_calculator_path = paths.reward_calculator_cs
        generator = RewardCodeGenerator()
        generator.generate_reward_calculator(best['parameters'], str(reward_calculator_path))

        print(f"[SUCCESS] Generated {reward_calculator_path}")
        print("\nTo deploy the best model:")
        print("  1. Build the C# project: dotnet build")
        print("  2. Copy the ONNX model to game assets")
        print("  3. Test in-game with RLModelInputProvider")

    # Show all experiments
    print_header("ALL EXPERIMENTS")
    print(f"{'ID':<6} {'Success':<10} {'Avg Reward':<15} {'Timestamp'}")
    print("-" * 80)

    for exp in tracker.get_history():
        marker = " [BEST]" if exp['id'] == best['id'] else ""
        print(f"{exp['id']:<6} {exp['results']['success_rate']:<10.1%} "
              f"{exp['results']['avg_reward']:<15.2f} "
              f"{exp['timestamp'][:19]}{marker}")

    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: experiments.json")
    print(f"Best parameters saved to: {reward_calculator_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run batch reward optimization experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run 10 experiments with default settings
  python run_batch_optimization.py --experiments 10

  # Run 20 experiments with custom training steps
  python run_batch_optimization.py --experiments 20 --train-steps 500000

  # Quick test with 5 experiments
  python run_batch_optimization.py --experiments 5 --train-steps 200000 --test-episodes 50
        """
    )

    parser.add_argument(
        '--experiments', '-n',
        type=int,
        default=10,
        help='Number of experiments to run (default: 10)'
    )

    parser.add_argument(
        '--train-steps', '-t',
        type=int,
        default=1000000,
        help='Training steps per experiment (default: 1000000)'
    )

    parser.add_argument(
        '--test-episodes', '-e',
        type=int,
        default=100,
        help='Test episodes per experiment (default: 100)'
    )

    args = parser.parse_args()

    # Validate arguments
    if args.experiments < 1:
        print("Error: --experiments must be at least 1")
        sys.exit(1)

    if args.train_steps < 10000:
        print("Error: --train-steps must be at least 10000")
        sys.exit(1)

    if args.test_episodes < 10:
        print("Error: --test-episodes must be at least 10")
        sys.exit(1)

    # Run batch optimization
    run_batch_optimization(
        n_experiments=args.experiments,
        train_steps=args.train_steps,
        test_episodes=args.test_episodes
    )


if __name__ == "__main__":
    main()
