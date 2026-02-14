"""
Quick Summary Script

Shows the best experiment results and parameters.
Perfect for checking results after an overnight optimization run.

Usage:
    python show_best_result.py
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# Import path configuration
from path_utils import PathConfig
from reward_optimizer import ExperimentTracker


def show_best_result() -> None:
    """Display the best experiment in a clear, readable format"""

    # Load experiments
    paths = PathConfig.get_instance()
    exp_file = paths.experiments_json
    if not exp_file.exists():
        print("No experiments.json found. Run some experiments first.")
        return

    with open(exp_file, 'r') as f:
        data = json.load(f)

    best = data.get('best_experiment')
    history = data.get('experiment_history', [])

    if not best:
        print("No experiments found.")
        return

    # Print summary
    print("\n" + "="*80)
    print("BEST EXPERIMENT SUMMARY".center(80))
    print("="*80 + "\n")

    print(f"Experiment ID: #{best['id']}")
    print(f"Timestamp: {best['timestamp']}")
    print(f"Model File: {best.get('model_path', 'models/ppo_vehicle_final.zip')}")
    print(f"\nRESULTS:")
    print(f"  Success Rate: {best['results']['success_rate']*100:.1f}%")
    print(f"  Average Reward: {best['results']['avg_reward']:.2f} +/- {best['results']['std_reward']:.2f}")
    print(f"  Average Episode Length: {best['results']['avg_length']:.1f} steps")
    print(f"  Episodes Tested: {best['results']['n_episodes']}")

    # Show refinement chain if applicable
    if best.get('parent_id'):
        tracker = ExperimentTracker()
        parent = tracker.get_experiment_by_id(best['parent_id'])
        if parent:
            print(f"\n[REFINEMENT] This is a refined experiment")
            print(f"  Original: #{parent['id']} (Success: {parent['results']['success_rate']:.1%}, Reward: {parent['results']['avg_reward']:.2f})")
            success_improvement = best['results']['success_rate'] - parent['results']['success_rate']
            reward_improvement = best['results']['avg_reward'] - parent['results']['avg_reward']
            print(f"  Improvement: {success_improvement:+.1%} success, {reward_improvement:+.2f} reward")

            if best.get('refinement_config'):
                rc = best['refinement_config']
                print(f"  Training: {rc.get('train_steps', 'N/A'):,} steps (original: {rc.get('original_train_steps', 'N/A'):,} steps)")
                print(f"  Type: {rc.get('refinement_type', 'N/A')}")

    print(f"\nPARAMETERS (copy these to your code):")
    print("-" * 80)
    params = best['parameters']

    # Define parameter display order (core parameters first, then alphabetically)
    core_params = [
        'progress_weight', 'speed_bonus_factor',
        'alignment_threshold', 'alignment_bonus_weight',
        'success_distance', 'success_reward', 'timeout_penalty'
    ]

    # Display core parameters first
    for param_name in core_params:
        if param_name in params:
            print(f"  {param_name}: {params[param_name]:.4f}")

    # Display all other parameters alphabetically
    other_params = sorted([k for k in params.keys() if k not in core_params])
    for param_name in other_params:
        value = params[param_name]
        # Show all parameters, mark zero values
        marker = " (disabled)" if value == 0.0 else ""
        print(f"  {param_name}: {value:.4f}{marker}")

    print("\n" + "="*80)
    print("ALL EXPERIMENTS RANKING".center(80))
    print("="*80 + "\n")

    # Sort by success rate
    sorted_experiments = sorted(history, key=lambda x: x['results']['success_rate'], reverse=True)

    print(f"{'Rank':<6} {'ID':<6} {'Success':<12} {'Avg Reward':<15} {'Timestamp'}")
    print("-" * 80)

    for rank, exp in enumerate(sorted_experiments[:10], 1):  # Top 10
        marker = " [BEST]" if exp['id'] == best['id'] else ""
        print(f"{rank:<6} {exp['id']:<6} {exp['results']['success_rate']*100:<11.1f}% "
              f"{exp['results']['avg_reward']:<15.2f} {exp['timestamp'][:19]}{marker}")

    if len(sorted_experiments) > 10:
        print(f"\n... and {len(sorted_experiments) - 10} more experiments")

    print(f"\nTotal experiments: {len(history)}")
    print(f"\nTo apply these parameters to RewardCalculator.cs:")
    print(f"  Run: python run_batch_optimization.py (applies best params after completion)")
    print(f"  Or manually copy the parameters shown above to your reward config.")


if __name__ == "__main__":
    show_best_result()
