"""
Test ExperimentSet functionality without running actual training

This script tests:
1. Creating an experiment set
2. Adding experiments to a set
3. Computing statistics
4. Comparing multiple sets
"""

import json
import os
import tempfile
from pathlib import Path
from reward_optimizer import ExperimentTracker, ExperimentSetManager


def test_experiment_set_basic():
    """Test basic experiment set creation and management"""

    # Create temporary database file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name
        # Write empty JSON structure
        json.dump({
            'experiment_history': [],
            'best_experiment': None,
            'experiment_sets': []
        }, f)

    try:
        print("="*80)
        print("TEST: ExperimentSet Basic Functionality")
        print("="*80)

        # Initialize tracker with temp database
        tracker = ExperimentTracker(db_path=temp_db)
        set_manager = ExperimentSetManager(tracker)

        # Test parameters
        test_params = {
            'progress_weight': 1.75,
            'speed_bonus_factor': 0.015,
            'success_distance': 1.5,
            'success_reward': 50.0
        }

        # Create experiment set
        print("\n[1] Creating experiment set...")
        set_id = set_manager.create_set(
            reward_params=test_params,
            train_steps=1000000,
            test_episodes=100,
            seeds=[101, 202, 303],
            name="test_set"
        )
        print(f"Created set #{set_id}")

        # Verify set was created
        experiment_set = set_manager.get_set(set_id)
        assert experiment_set is not None, "Failed to retrieve created set"
        assert experiment_set['name'] == "test_set"
        assert experiment_set['status'] == "pending"
        print("[SUCCESS] Set created correctly")

        # Add mock experiments
        print("\n[2] Adding mock experiments...")
        for i, seed in enumerate([101, 202, 303], start=1):
            # Create mock experiment
            exp_id = tracker.add_experiment(
                params=test_params,
                results={
                    'success_rate': 0.7 + i * 0.05,  # Varying success rates
                    'avg_reward': 40.0 + i * 5.0,
                    'std_reward': 10.0,
                    'avg_length': 250.0,
                    'n_episodes': 100
                },
                model_path=f"models/test_{seed}/model.zip",
                seed=seed,
                experiment_set_id=set_id
            )

            # Link to set
            set_manager.add_experiment_to_set(set_id, exp_id)
            print(f"  Added experiment #{exp_id} (seed={seed})")

        # Verify experiments were linked
        experiment_set = set_manager.get_set(set_id)
        assert len(experiment_set['experiment_ids']) == 3, "Should have 3 experiments"
        assert experiment_set['status'] == "completed", "Should be completed"
        print("[SUCCESS] All experiments added")

        # Test statistics
        print("\n[3] Computing statistics...")
        stats = experiment_set['statistics']

        print(f"  Median success rate: {stats['median_success_rate']:.1%}")
        print(f"  Median avg reward: {stats['median_avg_reward']:.2f}")
        print(f"  Std dev success rate: {stats['std_dev_success_rate']:.3f}")
        print(f"  Best run: Experiment #{stats['best_run']['experiment_id']} "
              f"(success: {stats['best_run']['success_rate']:.1%})")
        print(f"  Worst run: Experiment #{stats['worst_run']['experiment_id']} "
              f"(success: {stats['worst_run']['success_rate']:.1%})")

        assert stats['completed_runs'] == 3
        assert stats['total_runs'] == 3
        assert 0.75 <= stats['median_success_rate'] <= 0.85, "Median should be middle value"
        print("[SUCCESS] Statistics computed correctly")

        # Create second set for comparison
        print("\n[4] Creating second set for comparison...")
        set_id_2 = set_manager.create_set(
            reward_params={**test_params, 'progress_weight': 2.0},
            train_steps=1000000,
            test_episodes=100,
            seeds=[101, 202],
            name="test_set_2"
        )

        # Add mock experiments to second set
        for i, seed in enumerate([101, 202], start=1):
            exp_id = tracker.add_experiment(
                params={**test_params, 'progress_weight': 2.0},
                results={
                    'success_rate': 0.65 + i * 0.05,
                    'avg_reward': 35.0 + i * 5.0,
                    'std_reward': 12.0,
                    'avg_length': 260.0,
                    'n_episodes': 100
                },
                model_path=f"models/test2_{seed}/model.zip",
                seed=seed,
                experiment_set_id=set_id_2
            )
            set_manager.add_experiment_to_set(set_id_2, exp_id)

        print(f"Created set #{set_id_2}")

        # Compare sets
        print("\n[5] Comparing sets...")
        comparison = set_manager.compare_sets([set_id, set_id_2])
        assert comparison['comparison_count'] == 2
        print(f"  Comparing {comparison['comparison_count']} sets")

        for s in comparison['sets']:
            stats = s['statistics']
            print(f"  Set #{s['set_id']} ({s['name']}): "
                  f"median success = {stats['median_success_rate']:.1%}, "
                  f"completed = {stats['completed_runs']}/{stats['total_runs']}")

        print("[SUCCESS] Comparison works correctly")

        # Verify database structure
        print("\n[6] Verifying database structure...")
        with open(temp_db, 'r') as f:
            data = json.load(f)

        assert 'experiment_history' in data
        assert 'experiment_sets' in data
        assert 'best_experiment' in data
        assert len(data['experiment_history']) == 5  # 3 + 2 experiments
        assert len(data['experiment_sets']) == 2

        # Verify individual experiments have seed and experiment_set_id
        for exp in data['experiment_history']:
            assert 'seed' in exp, "Experiment should have seed field"
            assert 'experiment_set_id' in exp, "Experiment should have experiment_set_id field"

        print("[SUCCESS] Database structure is correct")

        print("\n" + "="*80)
        print("ALL TESTS PASSED!")
        print("="*80)

    finally:
        # Cleanup
        if os.path.exists(temp_db):
            os.remove(temp_db)


if __name__ == "__main__":
    test_experiment_set_basic()
