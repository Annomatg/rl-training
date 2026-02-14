"""
Compare refinement sets side-by-side

This script compares refinement sets to their parent experiments and to each other,
showing statistical improvements and best runs.

Usage:
    python compare_refinement_sets.py --set 1
    python compare_refinement_sets.py --sets 1,2,3
    python compare_refinement_sets.py --all
    python compare_refinement_sets.py --set 1 --export comparison.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from reward_optimizer import (
    ExperimentTracker,
    RefinementSetManager
)


def parse_set_ids(sets_str: str) -> List[int]:
    """Parse comma-separated set ID string into list of ints"""
    try:
        return [int(s.strip()) for s in sets_str.split(',')]
    except ValueError as e:
        print(f"[ERROR] Invalid set ID format: {sets_str}")
        print("Expected format: 1,2,3")
        sys.exit(1)


def print_refinement_set_comparison(sets_data: List[Dict], tracker: ExperimentTracker) -> None:
    """Print formatted comparison table of refinement sets"""

    if not sets_data:
        print("[INFO] No refinement sets to compare")
        return

    print("\n" + "="*100)
    print("REFINEMENT SET COMPARISON")
    print("="*100)

    for refinement_set in sets_data:
        set_id = refinement_set['set_id']
        parent_id = refinement_set['parent_experiment_id']
        stats = refinement_set['statistics']

        print(f"\nRefinement Set #{set_id}: {refinement_set['name']}")
        print(f"  Status: {refinement_set['status']}")
        print(f"  Created: {refinement_set['created_at']}")
        print(f"  Parent experiment: #{parent_id}")

        # Get parent experiment
        parent_exp = tracker.get_experiment_by_id(parent_id)
        if not parent_exp:
            print(f"  [WARNING] Parent experiment #{parent_id} not found")
            continue

        completed = stats.get('completed_runs', 0)
        total = stats.get('total_runs', 0)

        print(f"  Completed runs: {completed}/{total}")

        if completed == 0:
            print(f"  [INFO] No completed runs yet")
            continue

        # Parent baseline
        print(f"\n  Parent Experiment #{parent_id}:")
        print(f"    Success rate: {parent_exp['results']['success_rate']:.1%}")
        print(f"    Avg reward: {parent_exp['results']['avg_reward']:.2f}")

        # Refinement statistics
        print(f"\n  Refinement Statistics (across {completed} runs):")
        print(f"    Median success rate: {stats['median_success_rate']:.1%} (std: {stats['std_dev_success_rate']:.3f})")
        print(f"    Median avg reward: {stats['median_avg_reward']:.2f} (std: {stats['std_dev_avg_reward']:.2f})")

        # Improvement calculation
        success_improvement = stats['median_success_rate'] - parent_exp['results']['success_rate']
        reward_improvement = stats['median_avg_reward'] - parent_exp['results']['avg_reward']

        print(f"\n  Improvement vs. Parent:")
        print(f"    Success rate: {success_improvement:+.1%}")
        print(f"    Avg reward: {reward_improvement:+.2f}")

        # Best run
        if 'best_run' in stats:
            best = stats['best_run']
            print(f"\n  Best Run: Experiment #{best['experiment_id']}")
            print(f"    Success rate: {best['success_rate']:.1%}")
            print(f"    Avg reward: {best['avg_reward']:.2f}")

            # Get best run's model path
            best_exp = tracker.get_experiment_by_id(best['experiment_id'])
            if best_exp:
                print(f"    Model path: {best_exp['model_path']}")

        print(f"\n  Training Config:")
        print(f"    Train steps: {refinement_set['training_config']['train_steps']:,}")
        print(f"    Test episodes: {refinement_set['training_config']['test_episodes']}")
        print(f"    Seeds: {refinement_set['training_config']['seeds']}")

    print("\n" + "="*100)


def export_to_csv(sets_data: List[Dict], tracker: ExperimentTracker, output_path: str) -> None:
    """Export refinement set comparison to CSV"""

    if not sets_data:
        print("[INFO] No refinement sets to export")
        return

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            'Set ID', 'Name', 'Parent ID', 'Status',
            'Completed Runs', 'Total Runs',
            'Parent Success Rate', 'Parent Avg Reward',
            'Median Success Rate', 'Median Avg Reward',
            'Success Rate Std Dev', 'Avg Reward Std Dev',
            'Success Rate Improvement', 'Avg Reward Improvement',
            'Best Run ID', 'Best Success Rate', 'Best Avg Reward',
            'Train Steps', 'Test Episodes'
        ])

        # Data rows
        for refinement_set in sets_data:
            set_id = refinement_set['set_id']
            parent_id = refinement_set['parent_experiment_id']
            stats = refinement_set['statistics']

            # Get parent experiment
            parent_exp = tracker.get_experiment_by_id(parent_id)
            if not parent_exp:
                continue

            completed = stats.get('completed_runs', 0)
            total = stats.get('total_runs', 0)

            if completed == 0:
                # No data yet
                row = [
                    set_id,
                    refinement_set['name'],
                    parent_id,
                    refinement_set['status'],
                    completed,
                    total,
                    parent_exp['results']['success_rate'],
                    parent_exp['results']['avg_reward'],
                    '', '', '', '', '', '',  # No refinement stats yet
                    '', '', '',  # No best run yet
                    refinement_set['training_config']['train_steps'],
                    refinement_set['training_config']['test_episodes']
                ]
            else:
                # Calculate improvements
                success_improvement = stats['median_success_rate'] - parent_exp['results']['success_rate']
                reward_improvement = stats['median_avg_reward'] - parent_exp['results']['avg_reward']

                # Best run info
                best_run_id = stats.get('best_run', {}).get('experiment_id', '')
                best_success = stats.get('best_run', {}).get('success_rate', '')
                best_reward = stats.get('best_run', {}).get('avg_reward', '')

                row = [
                    set_id,
                    refinement_set['name'],
                    parent_id,
                    refinement_set['status'],
                    completed,
                    total,
                    parent_exp['results']['success_rate'],
                    parent_exp['results']['avg_reward'],
                    stats['median_success_rate'],
                    stats['median_avg_reward'],
                    stats['std_dev_success_rate'],
                    stats['std_dev_avg_reward'],
                    success_improvement,
                    reward_improvement,
                    best_run_id,
                    best_success,
                    best_reward,
                    refinement_set['training_config']['train_steps'],
                    refinement_set['training_config']['test_episodes']
                ]

            writer.writerow(row)

    print(f"[SUCCESS] Exported comparison to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare refinement sets")
    parser.add_argument("--set", type=int, metavar="SET_ID",
                       help="Compare a single refinement set to its parent")
    parser.add_argument("--sets", type=str, metavar="IDs",
                       help="Compare multiple refinement sets (comma-separated IDs)")
    parser.add_argument("--all", action="store_true",
                       help="Compare all refinement sets")
    parser.add_argument("--export", type=str, metavar="CSV_PATH",
                       help="Export comparison to CSV file")

    args = parser.parse_args()

    # Validate arguments
    if not (args.set or args.sets or args.all):
        print("[ERROR] Must specify --set, --sets, or --all")
        sys.exit(1)

    # Initialize tracker and manager
    tracker = ExperimentTracker()
    set_manager = RefinementSetManager(tracker)

    # Determine which sets to compare
    if args.all:
        all_sets = set_manager.get_refinement_sets()
        set_ids = [s['set_id'] for s in all_sets]
    elif args.sets:
        set_ids = parse_set_ids(args.sets)
    else:
        set_ids = [args.set]

    if not set_ids:
        print("[INFO] No refinement sets found")
        return

    # Fetch refinement sets with statistics
    sets_data = []
    for set_id in set_ids:
        refinement_set = set_manager.get_refinement_set(set_id)
        if refinement_set:
            sets_data.append(refinement_set)
        else:
            print(f"[WARNING] Refinement set #{set_id} not found")

    # Print comparison
    print_refinement_set_comparison(sets_data, tracker)

    # Export to CSV if requested
    if args.export:
        export_to_csv(sets_data, tracker, args.export)


if __name__ == "__main__":
    main()
