"""
Show all experiments from experiments.json
"""

import json
from pathlib import Path
from reward_optimizer import ExperimentTracker

def main():
    # ExperimentTracker now uses PathConfig by default
    tracker = ExperimentTracker()
    experiments = tracker.get_history()

    if not experiments:
        print("No experiments found in experiments.json")
        return

    print("="*100)
    print(f"EXPERIMENT HISTORY ({len(experiments)} experiments)")
    print("="*100)

    # Header
    print(f"{'ID':<4} {'Timestamp':<20} {'Success':<8} {'Avg Reward':<11} {'Model Path':<30}")
    print("-"*100)

    # List all experiments
    for exp in experiments:
        exp_id = exp['id']
        timestamp = exp['timestamp'][:19]  # Truncate microseconds
        success_rate = exp['results']['success_rate']
        avg_reward = exp['results']['avg_reward']
        model_path = exp.get('model_path', 'N/A')

        # Truncate long paths
        if len(model_path) > 30:
            model_path = "..." + model_path[-27:]

        print(f"{exp_id:<4} {timestamp:<20} {success_rate:>6.1%}   {avg_reward:>9.2f}   {model_path:<30}")

    # Show best experiment
    best = tracker.get_best()
    if best:
        print("\n" + "="*100)
        print("BEST EXPERIMENT")
        print("="*100)
        print(f"ID: {best['id']}")
        print(f"Success rate: {best['results']['success_rate']:.1%}")
        print(f"Avg reward: {best['results']['avg_reward']:.2f}")
        print(f"Model: {best.get('model_path', 'N/A')}")
        print("\nParameters:")
        for name, value in best['parameters'].items():
            print(f"  {name}: {value:.4f}")

    print("\n" + "="*100)
    print("USAGE")
    print("="*100)
    print("Test an experiment with its training parameters:")
    print("  python test_experiment.py <ID> [--test-episodes N] [--render]")
    print("\nExample:")
    print(f"  python test_experiment.py {experiments[-1]['id']} --test-episodes 100")
    print(f"  python test_experiment.py {experiments[-1]['id']} --test-episodes 100 --render")

if __name__ == "__main__":
    main()
