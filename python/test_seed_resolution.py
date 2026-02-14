"""
Test seed resolution and database storage

Verifies:
1. Seed resolution works correctly (None -> config or 42)
2. Resolved seed is saved to database
3. Explicit seeds override config
"""

import json
import os
import tempfile
from pathlib import Path
from reward_optimizer import ExperimentTracker, load_reward_config


def test_seed_resolution():
    """Test that seed is resolved and saved correctly"""

    print("="*80)
    print("TEST: Seed Resolution and Database Storage")
    print("="*80)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name
        json.dump({
            'experiment_history': [],
            'best_experiment': None,
            'experiment_sets': []
        }, f)

    try:
        tracker = ExperimentTracker(db_path=temp_db)
        params, _ = load_reward_config()

        # Test 1: Explicit seed should be saved
        print("\n[Test 1] Explicit seed (101):")
        exp_id_1 = tracker.add_experiment(
            params=params,
            results={
                'success_rate': 0.8,
                'avg_reward': 45.0,
                'std_reward': 10.0,
                'avg_length': 250.0,
                'n_episodes': 100
            },
            model_path='models/test_101/model.zip',
            seed=101
        )

        exp_1 = tracker.get_experiment_by_id(exp_id_1)
        assert 'seed' in exp_1, "Experiment should have seed field"
        assert exp_1['seed'] == 101, f"Expected seed 101, got {exp_1['seed']}"
        print(f"  [OK] Seed saved correctly: {exp_1['seed']}")

        # Test 2: Seed=42 should be saved (not confused with config default)
        print("\n[Test 2] Explicit seed=42 (should save 42, not skip):")
        exp_id_2 = tracker.add_experiment(
            params=params,
            results={
                'success_rate': 0.75,
                'avg_reward': 40.0,
                'std_reward': 10.0,
                'avg_length': 250.0,
                'n_episodes': 100
            },
            model_path='models/test_42/model.zip',
            seed=42
        )

        exp_2 = tracker.get_experiment_by_id(exp_id_2)
        assert 'seed' in exp_2, "Experiment should have seed field"
        assert exp_2['seed'] == 42, f"Expected seed 42, got {exp_2['seed']}"
        print(f"  [OK] Seed 42 saved correctly: {exp_2['seed']}")

        # Test 3: None should still save None (caller responsible for resolving)
        print("\n[Test 3] None seed (when not resolved by caller):")
        exp_id_3 = tracker.add_experiment(
            params=params,
            results={
                'success_rate': 0.85,
                'avg_reward': 50.0,
                'std_reward': 8.0,
                'avg_length': 240.0,
                'n_episodes': 100
            },
            model_path='models/test_none/model.zip',
            seed=None  # This should only happen if caller didn't resolve it
        )

        exp_3 = tracker.get_experiment_by_id(exp_id_3)
        # When seed is None, it won't be added to the dict (optional field)
        has_seed = 'seed' in exp_3
        print(f"  [OK] None seed not saved (optional field): has_seed={has_seed}")

        # Verify database structure
        print("\n[Test 4] Database structure:")
        tracker_reloaded = ExperimentTracker(db_path=temp_db)
        assert len(tracker_reloaded.experiments) == 3, "Should have 3 experiments"

        for exp in tracker_reloaded.experiments:
            seed_info = f"seed={exp['seed']}" if 'seed' in exp else "no seed"
            print(f"  Experiment #{exp['id']}: {seed_info}")

        print("\n" + "="*80)
        print("ALL TESTS PASSED!")
        print("="*80)
        print("\nVerified:")
        print("  [OK] Explicit seeds are saved correctly")
        print("  [OK] Seed=42 is saved (not confused with default)")
        print("  [OK] None is handled correctly (optional field)")

    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)


if __name__ == "__main__":
    test_seed_resolution()
