"""
Run an experiment set with multiple seeds for statistical comparison

Usage:
    python run_experiment_set.py --suggest  # Use Bayesian Optimization to suggest parameters
    python run_experiment_set.py --params params.json  # Use custom parameters
    python run_experiment_set.py --resume-set 3  # Resume an interrupted set
    python run_experiment_set.py --suggest --seeds 101,202,303  # Custom seed list
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from reward_optimizer import (
    load_reward_config,
    ExperimentTracker,
    ExperimentSetManager,
    BayesianOptimizer
)
from run_experiment import run_experiment


def parse_seeds(seeds_str: str) -> List[int]:
    """Parse comma-separated seed string into list of ints"""
    try:
        return [int(s.strip()) for s in seeds_str.split(',')]
    except ValueError as e:
        print(f"[ERROR] Invalid seed format: {seeds_str}")
        print("Expected format: 101,202,303,404")
        sys.exit(1)


def run_experiment_set_workflow(
    params: Dict[str, float],
    train_steps: int,
    test_episodes: int,
    seeds: List[int],
    name: Optional[str] = None,
    set_id: Optional[int] = None,
    scenario_level: Optional[int] = None
) -> int:
    """
    Run complete experiment set workflow.

    Args:
        params: Reward parameters to use
        train_steps: Training timesteps per experiment
        test_episodes: Test episodes per experiment
        seeds: List of seeds to use
        name: Optional name for the set
        set_id: Optional set ID to resume (if resuming)
        scenario_level: Optional scenario level override (0-2)

    Returns:
        Set ID
    """
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)

    # Create or resume experiment set
    if set_id is None:
        set_id = set_manager.create_set(
            reward_params=params,
            train_steps=train_steps,
            test_episodes=test_episodes,
            seeds=seeds,
            name=name,
            scenario_level=scenario_level
        )
    else:
        print(f"Resuming experiment set #{set_id}...")
        experiment_set = set_manager.get_set(set_id)
        if experiment_set is None:
            print(f"[ERROR] Experiment set #{set_id} not found")
            sys.exit(1)

        # Override parameters with set's original parameters
        params = experiment_set['reward_params']
        train_steps = experiment_set['training_config']['train_steps']
        test_episodes = experiment_set['training_config']['test_episodes']
        seeds = experiment_set['training_config']['seeds']
        scenario_level = experiment_set['training_config'].get('scenario_level', 2)

        # Find which seeds are already completed
        completed_exp_ids = experiment_set['experiment_ids']
        completed_seeds = []
        for exp_id in completed_exp_ids:
            exp = tracker.get_experiment_by_id(exp_id)
            if exp and 'seed' in exp:
                completed_seeds.append(exp['seed'])

        # Filter out completed seeds
        seeds = [s for s in seeds if s not in completed_seeds]

        if not seeds:
            print("[INFO] All experiments in this set are already completed!")
            stats = set_manager.compute_statistics(set_id)
            print_statistics(stats)
            return set_id

        print(f"Remaining seeds: {seeds}")

    # Run experiments for each seed
    total_seeds = len(seeds)
    for i, seed in enumerate(seeds, start=1):
        print("\n" + "="*80)
        print(f"EXPERIMENT SET #{set_id} - RUN {i}/{total_seeds} (seed={seed})")
        print("="*80)

        try:
            # Run single experiment
            results = run_experiment(
                params=params,
                train_steps=train_steps,
                test_episodes=test_episodes,
                seed=seed,
                scenario_level=scenario_level
            )

            # Save experiment and link to set
            exp_id = tracker.add_experiment(
                params=params,
                results=results,
                model_path=results['model_path'],
                seed=seed,
                experiment_set_id=set_id,
                scenario_level=scenario_level
            )

            # Link experiment to set
            set_manager.add_experiment_to_set(set_id, exp_id)

            print(f"\n[SUCCESS] Experiment #{exp_id} completed (seed={seed})")
            print(f"  Success rate: {results['success_rate']:.1%}")
            print(f"  Avg reward: {results['avg_reward']:.2f}")

        except Exception as e:
            print(f"\n[ERROR] Experiment failed for seed {seed}: {e}")
            print("Continuing with remaining seeds...")
            continue

    # Compute final statistics
    print("\n" + "="*80)
    print(f"EXPERIMENT SET #{set_id} - COMPLETE")
    print("="*80)

    experiment_set = set_manager.get_set(set_id)
    stats = experiment_set['statistics']

    print_statistics(stats)

    return set_id


def print_statistics(stats: Dict) -> None:
    """Print formatted statistics"""
    completed = stats.get('completed_runs', 0)
    total = stats.get('total_runs', 0)

    print(f"\nCompleted runs: {completed}/{total}")

    if completed == 0:
        return

    print(f"\nStatistics (across {completed} runs):")
    print(f"  Median success rate: {stats['median_success_rate']:.1%} (std: {stats['std_dev_success_rate']:.3f})")
    print(f"  Median avg reward: {stats['median_avg_reward']:.2f} (std: {stats['std_dev_avg_reward']:.2f})")
    print(f"  Median avg length: {stats['median_avg_length']:.1f} steps (std: {stats['std_dev_avg_length']:.1f})")

    if 'best_run' in stats:
        best = stats['best_run']
        print(f"\n  Best run: Experiment #{best['experiment_id']}")
        print(f"    Success rate: {best['success_rate']:.1%}")
        print(f"    Avg reward: {best['avg_reward']:.2f}")

    if 'worst_run' in stats:
        worst = stats['worst_run']
        print(f"\n  Worst run: Experiment #{worst['experiment_id']}")
        print(f"    Success rate: {worst['success_rate']:.1%}")
        print(f"    Avg reward: {worst['avg_reward']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Run experiment set with multiple seeds")
    parser.add_argument("--suggest", action="store_true",
                       help="Use Bayesian Optimization to suggest parameters")
    parser.add_argument("--params", type=str,
                       help="Path to JSON file with custom parameters")
    parser.add_argument("--resume-set", type=int, metavar="SET_ID",
                       help="Resume an interrupted experiment set")
    parser.add_argument("--train-steps", type=int, default=1000000,
                       help="Training timesteps per experiment (default: 1000000)")
    parser.add_argument("--test-episodes", type=int, default=100,
                       help="Test episodes per experiment (default: 100)")
    parser.add_argument("--seeds", type=str, default="101,202,303,404,505,606,707,808",
                       help="Comma-separated seed list (default: 101,202,303,404,505,606,707,808)")
    parser.add_argument("--name", type=str, default=None,
                       help="Optional name for this experiment set")
    parser.add_argument("--scenario-level", type=int, default=None, choices=[0, 1, 2],
                       help="Override scenario level (0=Static Target, 1=Moving Target, 2=Static Obstacles)")

    args = parser.parse_args()

    # Parse seeds
    seeds = parse_seeds(args.seeds)

    # Initialize tracker
    tracker = ExperimentTracker()

    # Determine parameters to use
    params = None
    set_id = None

    if args.resume_set:
        # Resuming - parameters will be loaded from set
        set_id = args.resume_set

    elif args.suggest:
        print("Using Bayesian Optimization to suggest parameters...")
        params, ranges = load_reward_config()
        optimizer = BayesianOptimizer(ranges)
        params = optimizer.suggest_next_params(tracker.get_history(), scenario_level=args.scenario_level)

        print("\nSuggested parameters:")
        print(json.dumps(params, indent=2))

    elif args.params:
        print(f"Loading parameters from {args.params}...")
        with open(args.params, 'r') as f:
            params = json.load(f)

    else:
        print("Using default parameters from reward_config.json...")
        params, _ = load_reward_config()

    # Run experiment set
    final_set_id = run_experiment_set_workflow(
        params=params,
        train_steps=args.train_steps,
        test_episodes=args.test_episodes,
        seeds=seeds,
        name=args.name,
        set_id=set_id,
        scenario_level=args.scenario_level
    )

    print(f"\n[SUCCESS] Experiment set #{final_set_id} complete!")


if __name__ == "__main__":
    main()
