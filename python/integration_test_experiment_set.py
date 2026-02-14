"""
Integration test for ExperimentSet with actual training

This test runs a small-scale experiment set with real training to verify:
1. Seed parameter is passed correctly to train.py
2. C# DLL integration works
3. Experiments are tracked in the set
4. Statistics are computed from real results
5. Full pipeline works end-to-end

WARNING: This test will take ~5-10 minutes to run (2 seeds × 50k steps each)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from reward_optimizer import (
    load_reward_config,
    ExperimentTracker,
    ExperimentSetManager
)
from run_experiment import run_experiment


def test_integration(auto_confirm=False):
    """Run integration test with actual training"""

    print("="*80)
    print("INTEGRATION TEST: ExperimentSet with Real Training")
    print("="*80)
    print("\nWARNING: This test will run actual training (~5-10 minutes)")
    print("  - 2 seeds: 101, 202")
    print("  - 50,000 training steps per seed")
    print("  - 20 test episodes per seed")
    print()

    if not auto_confirm:
        response = input("Continue? [y/N]: ")
        if response.lower() != 'y':
            print("Test cancelled")
            sys.exit(0)
    else:
        print("Auto-confirmed via --yes flag")

    # Load default parameters
    params, _ = load_reward_config()

    # Use minimal training config
    train_steps = 50000
    test_episodes = 20
    seeds = [101, 202]

    # Initialize managers
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)

    # Create experiment set
    print("\n[1/4] Creating experiment set...")
    set_id = set_manager.create_set(
        reward_params=params,
        train_steps=train_steps,
        test_episodes=test_episodes,
        seeds=seeds,
        name="integration_test"
    )
    print(f"Created set #{set_id}")

    # Run experiments
    print("\n[2/4] Running training experiments...")
    experiment_ids = []

    for i, seed in enumerate(seeds, start=1):
        print(f"\n{'='*80}")
        print(f"SEED {i}/{len(seeds)}: {seed}")
        print(f"{'='*80}")

        try:
            # Run experiment with this seed
            results = run_experiment(
                params=params,
                train_steps=train_steps,
                test_episodes=test_episodes,
                seed=seed
            )

            # Save experiment
            exp_id = tracker.add_experiment(
                params=params,
                results=results,
                model_path=results['model_path'],
                seed=seed,
                experiment_set_id=set_id
            )

            # Link to set
            set_manager.add_experiment_to_set(set_id, exp_id)
            experiment_ids.append(exp_id)

            print(f"\n[SUCCESS] Experiment #{exp_id} completed")
            print(f"  Seed: {seed}")
            print(f"  Success rate: {results['success_rate']:.1%}")
            print(f"  Avg reward: {results['avg_reward']:.2f}")

        except Exception as e:
            print(f"\n[ERROR] Experiment failed for seed {seed}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Verify set completion
    print("\n[3/4] Verifying experiment set...")
    experiment_set = set_manager.get_set(set_id)

    assert experiment_set is not None, "Failed to retrieve set"
    assert experiment_set['status'] == 'completed', f"Set status should be 'completed', got '{experiment_set['status']}'"
    assert len(experiment_set['experiment_ids']) == len(seeds), f"Should have {len(seeds)} experiments"

    print(f"Set #{set_id} status: {experiment_set['status']}")
    print(f"Experiments linked: {len(experiment_set['experiment_ids'])}/{len(seeds)}")

    # Display statistics
    print("\n[4/4] Computing statistics...")
    stats = experiment_set['statistics']

    print("\nStatistics:")
    print(f"  Median success rate: {stats['median_success_rate']:.1%}")
    print(f"  Std dev success rate: {stats['std_dev_success_rate']:.3f}")
    print(f"  Median avg reward: {stats['median_avg_reward']:.2f}")
    print(f"  Std dev avg reward: {stats['std_dev_avg_reward']:.2f}")
    print(f"  Median avg length: {stats['median_avg_length']:.1f} steps")

    print(f"\n  Best run: Experiment #{stats['best_run']['experiment_id']}")
    print(f"    Success rate: {stats['best_run']['success_rate']:.1%}")
    print(f"    Avg reward: {stats['best_run']['avg_reward']:.2f}")

    print(f"\n  Worst run: Experiment #{stats['worst_run']['experiment_id']}")
    print(f"    Success rate: {stats['worst_run']['success_rate']:.1%}")
    print(f"    Avg reward: {stats['worst_run']['avg_reward']:.2f}")

    # Verify database structure
    print("\nVerifying database structure...")
    tracker_reloaded = ExperimentTracker()

    for exp_id in experiment_ids:
        exp = tracker_reloaded.get_experiment_by_id(exp_id)
        assert exp is not None, f"Experiment #{exp_id} not found"
        assert 'seed' in exp, f"Experiment #{exp_id} missing 'seed' field"
        assert 'experiment_set_id' in exp, f"Experiment #{exp_id} missing 'experiment_set_id' field"
        assert exp['experiment_set_id'] == set_id, f"Experiment #{exp_id} has wrong set_id"
        print(f"  Experiment #{exp_id}: seed={exp['seed']}, set_id={exp['experiment_set_id']} [OK]")

    # Verify experiment_sets array exists
    assert len(tracker_reloaded.experiment_sets) > 0, "experiment_sets array is empty"
    found_set = False
    for s in tracker_reloaded.experiment_sets:
        if s['set_id'] == set_id:
            found_set = True
            break
    assert found_set, f"Set #{set_id} not found in experiment_sets array"

    print("\n" + "="*80)
    print("INTEGRATION TEST PASSED!")
    print("="*80)
    print("\nVerified:")
    print("  [OK] Seed parameter passed to train.py correctly")
    print("  [OK] C# DLL integration works")
    print("  [OK] Experiments tracked in set")
    print("  [OK] Statistics computed from real results")
    print("  [OK] Database structure is correct")
    print("  [OK] Full pipeline works end-to-end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integration test for ExperimentSet")
    parser.add_argument("--yes", "-y", action="store_true",
                       help="Auto-confirm without prompting")
    args = parser.parse_args()

    test_integration(auto_confirm=args.yes)
