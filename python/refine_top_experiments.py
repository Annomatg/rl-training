"""
Refine Top Experiments

Re-trains the best N experiments with higher iteration counts to refine results.
After broad exploration with quick training (e.g., 200k steps), this allows you to
invest more training time (e.g., 1M steps) on the most promising parameter configurations.

Usage:
    # Refine top 10 experiments with 1M training steps
    python refine_top_experiments.py --top 10 --train-steps 1000000

    # Refine top 5 with custom test episodes
    python refine_top_experiments.py --top 5 --train-steps 1000000 --test-episodes 200
"""

import argparse
import sys
import subprocess
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

from reward_optimizer import ExperimentTracker, load_reward_config


def extract_experiment_id_from_output(output: str) -> Optional[int]:
    """
    Extract experiment ID from run_experiment.py output.
    Looks for: "[SUCCESS] Saved as experiment #23"

    Args:
        output: stdout from run_experiment.py

    Returns:
        Experiment ID or None if not found
    """
    match = re.search(r'\[SUCCESS\] Saved as experiment #(\d+)', output)
    if match:
        return int(match.group(1))
    return None


def print_header(text: str) -> None:
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")


def calculate_combined_score(exp: Dict[str, Any]) -> float:
    """Calculate combined score (80% success + 20% normalized reward)"""
    success_rate = exp['results']['success_rate']
    avg_reward = exp['results'].get('avg_reward', 0.0)
    normalized_reward = max(0, min(1, (avg_reward + 20) / 120))
    return 0.8 * success_rate + 0.2 * normalized_reward


def refine_top_experiments(top_n: int = 10, train_steps: int = 1000000, test_episodes: int = 200, sort_by: str = 'score', auto_confirm: bool = False) -> None:
    """
    Refine the top N experiments with higher training steps

    Args:
        top_n: Number of top experiments to refine
        train_steps: Training steps for refinement (default: 1M)
        test_episodes: Test episodes for evaluation (default: 200)
        sort_by: 'score' (combined), 'success' (success rate only), or 'reward' (avg reward only)
        auto_confirm: If True, skip confirmation prompt (useful for testing/automation)
    """

    print_header("REFINE TOP EXPERIMENTS")
    print(f"Selecting top {top_n} experiments to refine")
    print(f"Training steps: {train_steps:,}")
    print(f"Test episodes: {test_episodes}")
    print(f"Sorting by: {sort_by}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load experiment history
    tracker = ExperimentTracker()
    history = tracker.get_history()

    if len(history) == 0:
        print("\n[ERROR] No experiments found in history!")
        sys.exit(1)

    print(f"\nTotal experiments in history: {len(history)}")

    # Sort experiments by chosen metric
    if sort_by == 'score':
        sorted_exps = sorted(history, key=calculate_combined_score, reverse=True)
        metric_name = "Combined Score"
    elif sort_by == 'success':
        sorted_exps = sorted(history, key=lambda e: e['results']['success_rate'], reverse=True)
        metric_name = "Success Rate"
    elif sort_by == 'reward':
        sorted_exps = sorted(history, key=lambda e: e['results'].get('avg_reward', 0.0), reverse=True)
        metric_name = "Avg Reward"
    else:
        print(f"[ERROR] Invalid sort_by: {sort_by}. Use 'score', 'success', or 'reward'")
        sys.exit(1)

    # Select top N
    top_experiments = sorted_exps[:top_n]

    # Show selection
    print_header(f"TOP {top_n} EXPERIMENTS (by {metric_name})")
    print(f"{'Rank':<6} {'Exp ID':<8} {'Success':<10} {'Avg Reward':<12} {'Score':<10} {'Avg Length':<12}")
    print("-" * 80)

    for rank, exp in enumerate(top_experiments, 1):
        score = calculate_combined_score(exp)
        print(f"{rank:<6} #{exp['id']:<7} {exp['results']['success_rate']:<10.1%} "
              f"{exp['results']['avg_reward']:<12.2f} {score:<10.3f} "
              f"{exp['results'].get('avg_length', 0):<12.1f}")

    # Ask for confirmation (unless auto_confirm is enabled)
    print(f"\n[INFO] This will run {top_n} training experiments with {train_steps:,} steps each.")
    print(f"[INFO] Training time varies based on hardware and parallel environment configuration")

    if not auto_confirm:
        response = input("\nProceed with refinement? (y/n): ").strip().lower()
        if response != 'y':
            print("[CANCELLED] Refinement cancelled by user")
            sys.exit(0)
    else:
        print("\n[AUTO-CONFIRM] Proceeding automatically (--yes flag enabled)")

    # Run refinement experiments
    print_header("STARTING REFINEMENT")

    refined_results = []

    for rank, exp in enumerate(top_experiments, 1):
        print_header(f"REFINING EXPERIMENT #{exp['id']} ({rank}/{top_n})")

        print(f"Original results (from experiment #{exp['id']}):")
        print(f"  Success rate: {exp['results']['success_rate']:.1%}")
        print(f"  Avg reward: {exp['results']['avg_reward']:.2f}")
        print(f"  Avg length: {exp['results'].get('avg_length', 0):.1f} steps")
        print(f"  Combined score: {calculate_combined_score(exp):.3f}")

        print("\nRe-training with higher iteration count...")
        print("Parameters:")
        for name, value in exp['parameters'].items():
            print(f"  {name}: {value:.4f}")

        try:
            # Get script directory for subprocess execution
            script_dir = Path(__file__).parent

            # Call run_experiment.py with --refine flag
            cmd = [
                'python', 'run_experiment.py',
                '--refine', str(exp['id']),
                '--train-steps', str(train_steps),
                '--test-episodes', str(test_episodes)
            ]

            print(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=script_dir)

            # Print output in real-time (show training progress)
            print(result.stdout)

            if result.returncode != 0:
                raise RuntimeError(f"run_experiment.py failed with code {result.returncode}:\n{result.stderr}")

            # Extract refined experiment ID from output
            refined_exp_id = extract_experiment_id_from_output(result.stdout)
            if refined_exp_id is None:
                raise RuntimeError("Failed to extract experiment ID from output")

            # Load refined experiment from database to get results
            refined_exp = tracker.get_experiment_by_id(refined_exp_id)
            results = refined_exp['results']

            # Calculate improvement
            old_score = calculate_combined_score(exp)
            new_score = calculate_combined_score({'results': results})
            improvement = new_score - old_score

            refined_results.append({
                'original_id': exp['id'],
                'refined_id': refined_exp_id,
                'old_success': exp['results']['success_rate'],
                'new_success': results['success_rate'],
                'old_reward': exp['results']['avg_reward'],
                'new_reward': results['avg_reward'],
                'old_score': old_score,
                'new_score': new_score,
                'improvement': improvement
            })

            print(f"\n[SUCCESS] Refined experiment saved as #{refined_exp_id}")
            print(f"  Original: {exp['results']['success_rate']:.1%} success, {exp['results']['avg_reward']:.2f} reward, {old_score:.3f} score")
            print(f"  Refined:  {results['success_rate']:.1%} success, {results['avg_reward']:.2f} reward, {new_score:.3f} score")

            if improvement > 0:
                print(f"  [IMPROVED] +{improvement:.3f} score improvement!")
            elif improvement < 0:
                print(f"  [DEGRADED] {improvement:.3f} score degradation")
            else:
                print(f"  [UNCHANGED] No change in score")

        except Exception as e:
            import traceback
            print(f"\n[ERROR] Refinement failed: {e}")
            print("\nFull traceback:")
            traceback.print_exc()
            print("Continuing with next experiment...")
            continue

    # Final summary
    print_header("REFINEMENT COMPLETE")

    if len(refined_results) == 0:
        print("[ERROR] No experiments were successfully refined!")
        sys.exit(1)

    print(f"{'Orig ID':<10} {'Refined ID':<12} {'Success Change':<18} {'Reward Change':<18} {'Score Change':<15}")
    print("-" * 80)

    for r in refined_results:
        success_change = r['new_success'] - r['old_success']
        reward_change = r['new_reward'] - r['old_reward']

        success_str = f"{success_change:+.1%}"
        reward_str = f"{reward_change:+.2f}"
        score_str = f"{r['improvement']:+.3f}"

        print(f"#{r['original_id']:<9} #{r['refined_id']:<11} {success_str:<18} {reward_str:<18} {score_str:<15}")

    # Show improvements
    improved = [r for r in refined_results if r['improvement'] > 0]
    degraded = [r for r in refined_results if r['improvement'] < 0]
    unchanged = [r for r in refined_results if r['improvement'] == 0]

    print(f"\n[SUMMARY]")
    print(f"  Improved: {len(improved)}/{len(refined_results)} experiments")
    print(f"  Degraded: {len(degraded)}/{len(refined_results)} experiments")
    print(f"  Unchanged: {len(unchanged)}/{len(refined_results)} experiments")

    if improved:
        best_improvement = max(improved, key=lambda r: r['improvement'])
        print(f"\n[BEST IMPROVEMENT]")
        print(f"  Experiment #{best_improvement['original_id']} → #{best_improvement['refined_id']}")
        print(f"  Score: {best_improvement['old_score']:.3f} → {best_improvement['new_score']:.3f} (+{best_improvement['improvement']:.3f})")
        print(f"  Success: {best_improvement['old_success']:.1%} → {best_improvement['new_success']:.1%}")

    # Show current best overall
    best = tracker.get_best()
    if best:
        print(f"\n[CURRENT BEST OVERALL]")
        print(f"  Experiment #{best['id']}")
        print(f"  Success rate: {best['results']['success_rate']:.1%}")
        print(f"  Avg reward: {best['results']['avg_reward']:.2f}")
        print(f"  Combined score: {calculate_combined_score(best):.3f}")

    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    parser = argparse.ArgumentParser(
        description="Refine top experiments with higher training steps",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Refine top 10 experiments with 1M training steps
  python refine_top_experiments.py --top 10 --train-steps 1000000

  # Refine top 5 with custom settings
  python refine_top_experiments.py --top 5 --train-steps 1000000 --test-episodes 200

  # Sort by success rate instead of combined score
  python refine_top_experiments.py --top 10 --sort-by success

  # Auto-confirm for testing/automation (skip prompt)
  python refine_top_experiments.py --top 1 --train-steps 10000 --yes
        """
    )

    parser.add_argument(
        '--top', '-n',
        type=int,
        default=10,
        help='Number of top experiments to refine (default: 10)'
    )

    parser.add_argument(
        '--train-steps', '-t',
        type=int,
        default=1000000,
        help='Training steps for refinement (default: 1000000)'
    )

    parser.add_argument(
        '--test-episodes', '-e',
        type=int,
        default=200,
        help='Test episodes for evaluation (default: 200)'
    )

    parser.add_argument(
        '--sort-by', '-s',
        type=str,
        default='score',
        choices=['score', 'success', 'reward'],
        help='Metric to sort by: score (combined), success (success rate), reward (avg reward). Default: score'
    )

    parser.add_argument(
        '--yes', '-y',
        action='store_true',
        help='Auto-confirm without prompting (useful for automated testing)'
    )

    args = parser.parse_args()

    # Validate arguments
    if args.top < 1:
        print("Error: --top must be at least 1")
        sys.exit(1)

    if args.train_steps < 10000:
        print("Error: --train-steps must be at least 10000")
        sys.exit(1)

    if args.test_episodes < 10:
        print("Error: --test-episodes must be at least 10")
        sys.exit(1)

    # Run refinement
    refine_top_experiments(
        top_n=args.top,
        train_steps=args.train_steps,
        test_episodes=args.test_episodes,
        sort_by=args.sort_by,
        auto_confirm=args.yes
    )


if __name__ == "__main__":
    main()
