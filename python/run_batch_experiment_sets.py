"""
Batch Experiment Sets with Isolated Bayesian Optimization

Runs X experiment sets overnight, where each set:
- Uses N seeds (default 8) for statistical robustness
- Gets parameters from Bayesian Optimization
- Optimizer learns ONLY from experiment sets (isolated, no individual experiments)

Usage:
    python run_batch_experiment_sets.py --num-sets 10
    python run_batch_experiment_sets.py --num-sets 3 --seeds 101,202,303 --train-steps 200000
    python run_batch_experiment_sets.py --num-sets 10 --resume

Results saved to experiments.json
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from reward_optimizer import (
    ExperimentTracker,
    ExperimentSetManager,
    BayesianOptimizer,
    load_reward_config,
    get_matching_pending_sets
)
from run_experiment_set import run_experiment_set_workflow, parse_seeds


def print_header(text: str) -> None:
    """Print a formatted section header"""
    # IMPORTANT: flush=True required for real-time log visibility in frontend
    print("\n" + "="*80, flush=True)
    print(text.center(80), flush=True)
    print("="*80 + "\n", flush=True)


def convert_sets_to_optimizer_history(set_manager: ExperimentSetManager) -> List[Dict]:
    """
    Convert completed experiment sets to optimizer-compatible format.
    Uses median statistics as representative values.

    Args:
        set_manager: ExperimentSetManager instance

    Returns:
        List of synthetic experiments using set median statistics
    """
    history = []

    for exp_set in set_manager.tracker.experiment_sets:
        if exp_set['status'] == 'completed':
            stats = exp_set['statistics']

            # Only include sets with completed runs
            if stats.get('completed_runs', 0) > 0:
                # Create synthetic experiment using median values
                synthetic_exp = {
                    'id': f"set_{exp_set['set_id']}",
                    'parameters': exp_set['reward_params'],
                    'results': {
                        'success_rate': stats['median_success_rate'],
                        'avg_reward': stats['median_avg_reward']
                    }
                }

                # Include scenario_level for filtering by scenario
                scenario_level = exp_set.get('training_config', {}).get('scenario_level')
                if scenario_level is not None:
                    synthetic_exp['scenario_level'] = scenario_level

                history.append(synthetic_exp)

    return history


def calculate_set_score(exp_set: Dict) -> float:
    """
    Calculate combined score for an experiment set.

    Args:
        exp_set: Experiment set dict with statistics

    Returns:
        Combined score (80% success + 20% normalized reward)
    """
    stats = exp_set.get('statistics', {})
    if stats.get('completed_runs', 0) == 0:
        return 0.0

    success_rate = stats['median_success_rate']
    avg_reward = stats['median_avg_reward']

    # Normalize reward to 0-1 range (assuming typical range -20 to 100)
    normalized_reward = max(0, min(1, (avg_reward + 20) / 120))

    # Combined score (80% success + 20% reward)
    return 0.8 * success_rate + 0.2 * normalized_reward




def print_progress(current: int, total: int, best_set: Optional[Dict]) -> None:
    """
    Print overall batch progress bar.

    Args:
        current: Current set number (1-indexed)
        total: Total number of sets
        best_set: Best experiment set so far (or None)
    """
    percent = (current / total) * 100
    filled = int(percent / 2)
    bar = "[" + "#" * filled + "-" * (50 - filled) + "]"

    print(f"\nOverall Progress: {bar} {percent:.0f}% ({current}/{total} sets)", flush=True)

    if best_set:
        stats = best_set['statistics']
        print(f"Best Set So Far: #{best_set['set_id']} - "
              f"{stats['median_success_rate']:.1%} success, "
              f"{stats['median_avg_reward']:.2f} reward", flush=True)


def print_final_report(set_manager: ExperimentSetManager, set_ids: List[int]) -> None:
    """
    Print final report with top 5 sets and best parameters.

    Args:
        set_manager: ExperimentSetManager instance
        set_ids: List of set IDs that were run
    """
    print_header("BATCH EXPERIMENT SETS COMPLETE")

    # Get all completed sets
    completed_sets = []
    for set_id in set_ids:
        exp_set = set_manager.get_set(set_id)
        if exp_set and exp_set['statistics'].get('completed_runs', 0) > 0:
            completed_sets.append(exp_set)

    if not completed_sets:
        print("\nNo completed experiment sets found.", flush=True)
        return

    # Sort by combined score
    completed_sets.sort(key=calculate_set_score, reverse=True)

    # Print top 5
    print("=== TOP 5 EXPERIMENT SETS ===", flush=True)
    print(f"{'Rank':<6} {'Set ID':<8} {'Med Success':<15} {'Med Reward':<15} {'Score':<10} {'Name'}", flush=True)
    print("-" * 80, flush=True)

    for rank, exp_set in enumerate(completed_sets[:5], start=1):
        stats = exp_set['statistics']
        score = calculate_set_score(exp_set)
        print(f"{rank:<6} #{exp_set['set_id']:<7} {stats['median_success_rate']:<15.1%} "
              f"{stats['median_avg_reward']:<15.2f} {score:<10.3f} {exp_set['name']}", flush=True)

    # Print best set details
    best_set = completed_sets[0]
    stats = best_set['statistics']

    print(f"\n=== BEST EXPERIMENT SET: #{best_set['set_id']} ===", flush=True)
    print(f"Name: {best_set['name']}", flush=True)
    print(f"Score: {calculate_set_score(best_set):.3f}", flush=True)

    print(f"\nStatistics (across {stats['completed_runs']} runs):", flush=True)
    print(f"  Median success rate: {stats['median_success_rate']:.1%} (std: {stats['std_dev_success_rate']:.3f})", flush=True)
    print(f"  Median avg reward: {stats['median_avg_reward']:.2f} (std: {stats['std_dev_avg_reward']:.2f})", flush=True)

    if 'best_run' in stats:
        best_run = stats['best_run']
        print(f"  Best run: Experiment #{best_run['experiment_id']} ({best_run['success_rate']:.1%} success)", flush=True)

    if 'worst_run' in stats:
        worst_run = stats['worst_run']
        print(f"  Worst run: Experiment #{worst_run['experiment_id']} ({worst_run['success_rate']:.1%} success)", flush=True)

    print("\nBest parameters:", flush=True)
    for name, value in best_set['reward_params'].items():
        print(f"  {name}: {value:.4f}", flush=True)

    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Results saved to: experiments.json", flush=True)


def run_batch_experiment_sets(
    num_sets: int = 10,
    train_steps: int = 1000000,
    test_episodes: int = 100,
    seeds: List[int] = None,
    resume: bool = False,
    name_prefix: str = "batch_set",
    scenario_level: int = 2
) -> None:
    """
    Run N experiment sets automatically using Bayesian Optimization.
    Optimizer learns ONLY from experiment sets (isolated, no individual experiments).

    Args:
        num_sets: Number of experiment sets to run
        train_steps: Training steps per experiment
        test_episodes: Test episodes per experiment
        seeds: List of seeds to use per set (default: [101,202,303,404,505,606,707,808])
        resume: Resume interrupted batch (skip completed sets)
        name_prefix: Prefix for set names
        scenario_level: Scenario level for all sets (0=Static Target, 1=Moving Target, 2=Static Obstacles)
    """

    if seeds is None:
        seeds = [101, 202, 303, 404, 505, 606, 707, 808]

    print_header("BATCH EXPERIMENT SETS")
    print(f"Starting automated experiment set optimization", flush=True)
    print(f"Sets to run: {num_sets}", flush=True)
    print(f"Seeds per set: {len(seeds)} ({seeds})", flush=True)
    print(f"Training steps: {train_steps:,}", flush=True)
    print(f"Test episodes: {test_episodes}", flush=True)
    print(f"Scenario level: {scenario_level}", flush=True)
    print(f"Resume mode: {resume}", flush=True)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    # Load configuration
    params, ranges = load_reward_config()

    # Initialize tracker, set manager, and optimizer
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)
    optimizer = BayesianOptimizer(ranges)

    # Determine which sets to run
    if resume:
        print("\n[RESUME] Analyzing existing experiment sets...", flush=True)

        # Find sets with matching config
        matching_pending, completed_ids = get_matching_pending_sets(
            set_manager.tracker.experiment_sets,
            train_steps,
            seeds
        )

        # Report mismatched sets
        all_sets = set_manager.tracker.experiment_sets
        mismatched = [s for s in all_sets
                      if s['training_config']['train_steps'] != train_steps
                      or s['training_config']['seeds'] != seeds]

        if mismatched:
            print(f"[WARNING] Skipping {len(mismatched)} sets with different config", flush=True)

        print(f"[RESUME] Found {len(completed_ids)} completed, {len(matching_pending)} pending/in-progress", flush=True)

        # Calculate new sets to create for this batch
        # --num-sets N means "do N sets of work", so:
        # - Resume pending sets first
        # - Create new sets to reach N total work in this batch
        # Example: --num-sets 20, with 3 pending -> resume 3, create 17 new
        sets_to_create = max(0, num_sets - len(matching_pending))

        print(f"[RESUME] Plan: resume {len(matching_pending)} pending, then create {sets_to_create} new (total work: {num_sets} sets)", flush=True)
    else:
        matching_pending = []
        completed_ids = []
        sets_to_create = num_sets

    # Show existing experiment sets
    existing_completed = [s for s in set_manager.tracker.experiment_sets
                          if s['status'] == 'completed']

    if existing_completed:
        print(f"\nPrevious completed sets: {len(existing_completed)}", flush=True)
        best_existing = max(existing_completed, key=calculate_set_score)
        stats = best_existing['statistics']
        print(f"Best so far: Set #{best_existing['set_id']} with "
              f"{stats['median_success_rate']:.1%} success", flush=True)
    else:
        print("\nNo previous completed sets found", flush=True)

    # Track best set and completed set IDs
    best_set = None
    best_score = 0.0
    completed_set_ids = []

    # Phase 1: Resume pending sets with their stored params
    for i, exp_set in enumerate(matching_pending, start=1):
        set_id = exp_set['set_id']
        print_header(f"RESUMING SET #{set_id} ({i}/{len(matching_pending)})")

        print(f"Using stored parameters from set #{set_id}", flush=True)

        stored_scenario_level = exp_set['training_config'].get('scenario_level', 2)

        try:
            result_id = run_experiment_set_workflow(
                params=exp_set['reward_params'],  # USE STORED PARAMS
                train_steps=exp_set['training_config']['train_steps'],
                test_episodes=exp_set['training_config']['test_episodes'],
                seeds=exp_set['training_config']['seeds'],
                name=exp_set['name'],
                set_id=set_id,  # PASS SET_ID TO RESUME!
                scenario_level=stored_scenario_level
            )
            completed_set_ids.append(result_id)

            # Get completed set with statistics
            completed_set = set_manager.get_set(result_id)

            if completed_set and completed_set['statistics'].get('completed_runs', 0) > 0:
                # Update best set
                current_score = calculate_set_score(completed_set)
                if current_score > best_score:
                    best_score = current_score
                    best_set = completed_set

                # Display progress
                total_work = len(matching_pending) + sets_to_create
                print_progress(i, total_work, best_set)

            print(f"\n[SUCCESS] Resumed experiment set #{set_id}", flush=True)

        except Exception as e:
            print(f"\n[ERROR] Failed to resume set #{set_id}: {e}", flush=True)
            print("Continuing with next set...", flush=True)
            continue

    # Phase 2: Create new sets with Bayesian Optimization
    for i in range(sets_to_create):
        set_num = len(set_manager.tracker.experiment_sets) + 1
        progress_num = len(matching_pending) + i + 1
        total_work = len(matching_pending) + sets_to_create
        print_header(f"NEW SET {i+1}/{sets_to_create} (Overall: {progress_num}/{total_work})")

        # Get optimizer history (ISOLATED - only completed sets)
        history = convert_sets_to_optimizer_history(set_manager)

        # Suggest parameters using Bayesian Optimization (filtered by scenario)
        suggested_params = optimizer.suggest_next_params(history, scenario_level=scenario_level)

        if not history:
            print("Using midpoint parameters (no completed sets yet)", flush=True)
        elif len(history) < 3:
            print(f"Using random search ({len(history)} completed sets, need 3+ for Bayesian Optimization)", flush=True)
        else:
            print(f"Using Bayesian Optimization (learning from {len(history)} completed sets)", flush=True)

        print("\nSuggested parameters:", flush=True)
        for name, value in suggested_params.items():
            print(f"  {name}: {value:.4f}", flush=True)

        try:
            # Run experiment set workflow
            set_id = run_experiment_set_workflow(
                params=suggested_params,
                train_steps=train_steps,
                test_episodes=test_episodes,
                seeds=seeds,
                name=f"{name_prefix}_{set_num}",
                scenario_level=scenario_level
            )

            # Track this set ID
            completed_set_ids.append(set_id)

            # Get completed set with statistics
            completed_set = set_manager.get_set(set_id)

            if completed_set and completed_set['statistics'].get('completed_runs', 0) > 0:
                # Update best set
                current_score = calculate_set_score(completed_set)
                if current_score > best_score:
                    best_score = current_score
                    best_set = completed_set

                # Display progress
                print_progress(progress_num, total_work, best_set)

            print(f"\n[SUCCESS] Experiment set #{set_id} completed", flush=True)

        except Exception as e:
            print(f"\n[ERROR] New set failed: {e}", flush=True)
            print("Continuing with next set...", flush=True)
            continue

        # Reload tracker after each set to see newly completed sets
        # (run_experiment_set_workflow creates its own tracker, so we need to reload)
        tracker = ExperimentTracker()
        set_manager = ExperimentSetManager(tracker)
        print(f"[INFO] Reloaded tracker: now tracking {len(tracker.experiment_sets)} experiment sets", flush=True)

    # Final reload to get latest data for summary
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)

    # Final report
    print_final_report(set_manager, completed_set_ids)


def main():
    parser = argparse.ArgumentParser(
        description="Run batch experiment sets with Bayesian Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Overnight run: 10 sets × 8 seeds = 80 experiments
  python run_batch_experiment_sets.py --num-sets 10

  # Fast test: 3 sets × 3 seeds = 9 experiments
  python run_batch_experiment_sets.py --num-sets 3 --seeds 101,202,303 --train-steps 200000

  # Resume interrupted batch
  python run_batch_experiment_sets.py --num-sets 10 --resume

  # Long training run
  python run_batch_experiment_sets.py --num-sets 20 --train-steps 2000000

  # Custom naming
  python run_batch_experiment_sets.py --num-sets 10 --name-prefix "vehicle_v2"
        """
    )

    parser.add_argument(
        '--num-sets', '-n',
        type=int,
        default=10,
        help='Number of experiment sets to run (default: 10)'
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

    parser.add_argument(
        '--seeds', '-s',
        type=str,
        default="101,202,303,404,505,606,707,808",
        help='Comma-separated seed list (default: 101,202,303,404,505,606,707,808)'
    )

    parser.add_argument(
        '--resume', '-r',
        action='store_true',
        help='Resume interrupted batch (skip completed sets)'
    )

    parser.add_argument(
        '--name-prefix',
        type=str,
        default="batch_set",
        help='Prefix for set names (default: "batch_set")'
    )

    parser.add_argument(
        '--scenario-level',
        type=int,
        default=2,
        choices=[0, 1, 2],
        help='Scenario level (0=Static Target, 1=Moving Target, 2=Static Obstacles, default: 2)'
    )

    args = parser.parse_args()

    # Validate arguments
    if args.num_sets < 1:
        print("Error: --num-sets must be at least 1")
        sys.exit(1)

    if args.train_steps < 10000:
        print("Error: --train-steps must be at least 10000")
        sys.exit(1)

    if args.test_episodes < 10:
        print("Error: --test-episodes must be at least 10")
        sys.exit(1)

    # Parse seeds
    seeds = parse_seeds(args.seeds)

    if len(seeds) < 1:
        print("Error: At least 1 seed required")
        sys.exit(1)

    # Run batch experiment sets
    run_batch_experiment_sets(
        num_sets=args.num_sets,
        train_steps=args.train_steps,
        test_episodes=args.test_episodes,
        seeds=seeds,
        resume=args.resume,
        name_prefix=args.name_prefix,
        scenario_level=args.scenario_level
    )


if __name__ == "__main__":
    main()
