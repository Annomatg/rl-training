"""
Display experiment results and optimization status

Usage:
    python show_results.py              # Show summary
    python show_results.py --all        # Show all experiments
    python show_results.py --best       # Show best parameters in detail
    python show_results.py --plot       # Plot success rate over time (requires matplotlib)
"""

import argparse
import json
from pathlib import Path
from reward_optimizer import ExperimentTracker


def show_summary(tracker: ExperimentTracker):
    """Show optimization summary"""
    experiments = tracker.get_history()
    best = tracker.get_best()

    print("="*80)
    print("RL REWARD OPTIMIZATION - SUMMARY")
    print("="*80)

    if not experiments:
        print("\nNo experiments recorded yet.")
        print("Run: python run_experiment.py --suggest")
        return

    print(f"\nTotal experiments: {len(experiments)}")

    if best:
        print(f"\n🏆 BEST MODEL (Experiment #{best['id']})")
        print(f"   Success rate: {best['results']['success_rate']:.1%}")
        print(f"   Average reward: {best['results']['avg_reward']:.2f}")
        print(f"   Model: {best['model_path']}")
        print(f"   Timestamp: {best['timestamp']}")

        # Show improvement over baseline
        baseline_success = 0.50  # User's baseline
        improvement = (best['results']['success_rate'] - baseline_success) * 100
        print(f"   Improvement: +{improvement:.1f}% vs baseline (50%)")

    # Recent experiments
    print(f"\n📊 RECENT EXPERIMENTS (last 5)")
    print("-" * 80)
    for exp in sorted(experiments, key=lambda x: x['id'], reverse=True)[:5]:
        is_best = best and exp['id'] == best['id']
        marker = "⭐" if is_best else "  "
        print(f"{marker} #{exp['id']:3d} | Success: {exp['results']['success_rate']:>6.1%} | "
              f"Reward: {exp['results']['avg_reward']:>6.2f} | {exp['timestamp']}")

    print("-" * 80)


def show_all_experiments(tracker: ExperimentTracker):
    """Show all experiments"""
    experiments = tracker.get_history()
    best = tracker.get_best()

    print("="*80)
    print("ALL EXPERIMENTS")
    print("="*80)

    if not experiments:
        print("\nNo experiments recorded yet.")
        return

    print(f"\n{'ID':<4} {'Success':<8} {'Avg Reward':<12} {'Avg Length':<12} {'Timestamp':<20}")
    print("-" * 80)

    for exp in experiments:
        is_best = best and exp['id'] == best['id']
        marker = "⭐" if is_best else ""

        print(f"{exp['id']:<4} "
              f"{exp['results']['success_rate']:<8.1%} "
              f"{exp['results']['avg_reward']:<12.2f} "
              f"{exp['results']['avg_length']:<12.1f} "
              f"{exp['timestamp']:<20} {marker}")

    print("-" * 80)


def show_best_parameters(tracker: ExperimentTracker):
    """Show best experiment parameters in detail"""
    best = tracker.get_best()

    print("="*80)
    print("BEST MODEL - DETAILED PARAMETERS")
    print("="*80)

    if not best:
        print("\nNo experiments recorded yet.")
        return

    print(f"\nExperiment #{best['id']}")
    print(f"Timestamp: {best['timestamp']}")
    print(f"Model: {best['model_path']}")

    print("\n📈 RESULTS:")
    print(f"  Success rate: {best['results']['success_rate']:.1%} ({best['results'].get('success_count', 0)}/{best['results'].get('n_episodes', 0)} episodes)")
    print(f"  Average reward: {best['results']['avg_reward']:.2f} ± {best['results']['std_reward']:.2f}")
    print(f"  Average episode length: {best['results']['avg_length']:.1f} steps")

    print("\n⚙️  PARAMETERS:")
    for name, value in sorted(best['parameters'].items()):
        # Load config to get parameter description
        config_path = Path(__file__).parent / "reward_config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
                desc = config['parameters'].get(name, {}).get('description', '')
                print(f"  {name:30s}: {value:8.4f}  # {desc}")
        else:
            print(f"  {name:30s}: {value:8.4f}")

    print("\n📋 TO REPRODUCE:")
    print(f"  python run_experiment.py --params best_params.json")
    print("\n  Where best_params.json contains:")
    print(json.dumps(best['parameters'], indent=4))

    print("\n📦 TO DEPLOY:")
    print("  1. Copy RewardCalculator.cs from RLTraining/CarsProto.RLEnvironment/")
    print(f"  2. Copy model from {best['model_path']}")
    print("  3. Use RLModelInputProvider in game")


def plot_progress(tracker: ExperimentTracker):
    """Plot success rate over experiments"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Error: matplotlib not installed")
        print("Install with: pip install matplotlib")
        return

    experiments = tracker.get_history()

    if not experiments:
        print("No experiments to plot.")
        return

    # Extract data
    ids = [exp['id'] for exp in experiments]
    success_rates = [exp['results']['success_rate'] * 100 for exp in experiments]
    avg_rewards = [exp['results']['avg_reward'] for exp in experiments]

    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Plot success rate
    ax1.plot(ids, success_rates, marker='o', linewidth=2, markersize=6)
    ax1.axhline(y=50, color='r', linestyle='--', label='Baseline (50%)')
    if tracker.get_best():
        best_rate = tracker.get_best()['results']['success_rate'] * 100
        ax1.axhline(y=best_rate, color='g', linestyle='--', label=f'Best ({best_rate:.1f}%)')
    ax1.set_xlabel('Experiment ID')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_title('RL Training Optimization Progress - Success Rate')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot average reward
    ax2.plot(ids, avg_rewards, marker='s', linewidth=2, markersize=6, color='orange')
    ax2.set_xlabel('Experiment ID')
    ax2.set_ylabel('Average Reward')
    ax2.set_title('RL Training Optimization Progress - Average Reward')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    output_path = Path(__file__).parent / "optimization_progress.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved to: {output_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Show experiment results")
    parser.add_argument("--all", action="store_true", help="Show all experiments")
    parser.add_argument("--best", action="store_true", help="Show best parameters in detail")
    parser.add_argument("--plot", action="store_true", help="Plot progress over time")

    args = parser.parse_args()

    tracker = ExperimentTracker()

    if args.all:
        show_all_experiments(tracker)
    elif args.best:
        show_best_parameters(tracker)
    elif args.plot:
        plot_progress(tracker)
    else:
        show_summary(tracker)


if __name__ == "__main__":
    main()
