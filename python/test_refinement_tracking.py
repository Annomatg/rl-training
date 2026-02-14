"""
Test script for refinement tracking functionality

This script tests the new parent_id and refinement_config tracking
without actually running full training experiments.
"""

import json
import sys
import tempfile
import os
from pathlib import Path
from reward_optimizer import ExperimentTracker

def test_refinement_tracking():
    """Test that refinement tracking works correctly"""

    print("="*80)
    print("TESTING REFINEMENT TRACKING".center(80))
    print("="*80)

    # Create temporary database with sample data
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name
        json.dump({
            'experiment_history': [
                {
                    'id': 1,
                    'timestamp': '2024-01-15T10:00:00',
                    'parameters': {
                        'progress_weight': 1.5,
                        'off_track_penalty': -50.0,
                        'checkpoint_reward': 10.0
                    },
                    'results': {
                        'success_rate': 0.75,
                        'avg_reward': 45.0,
                        'std_reward': 10.0,
                        'avg_length': 250.0,
                        'n_episodes': 100
                    },
                    'model_path': 'models/test_001/model.zip'
                }
            ],
            'best_experiment': None,
            'experiment_sets': [],
            'refinement_sets': []
        }, f)

    try:
        # Use temporary database instead of real one
        tracker = ExperimentTracker(db_path=temp_db)
        history = tracker.get_history()

        if len(history) == 0:
            print("\n[ERROR] No experiments found in test database.")
            return False

        print(f"\nLoaded {len(history)} existing experiments")

        # Test 1: get_experiment_by_id()
        print("\n[TEST 1] Testing get_experiment_by_id()")
        exp_1 = tracker.get_experiment_by_id(1)
        if exp_1 and exp_1['id'] == 1:
            print(f"  [PASS] Successfully retrieved experiment #1")
            print(f"    Success rate: {exp_1['results']['success_rate']:.1%}")
        else:
            print(f"  [FAIL] Could not retrieve experiment #1")
            return False

        # Test 2: get_experiment_by_id() with invalid ID
        print("\n[TEST 2] Testing get_experiment_by_id() with invalid ID")
        exp_invalid = tracker.get_experiment_by_id(99999)
        if exp_invalid is None:
            print(f"  [PASS] Correctly returned None for invalid ID")
        else:
            print(f"  [FAIL] Should return None for invalid ID")
            return False

        # Test 3: Add experiment with parent_id and refinement_config
        print("\n[TEST 3] Testing add_experiment() with refinement tracking")

        # Use parameters from experiment #1
        test_params = exp_1['parameters']
        test_results = {
            'success_rate': 0.5,
            'avg_reward': 50.0,
            'std_reward': 10.0,
            'avg_length': 500.0,
            'n_episodes': 100
        }
        test_model_path = "models/test_refinement/model.zip"
        test_parent_id = 1
        test_refinement_config = {
            'train_steps': 1000000,
            'original_train_steps': 200000,
            'refinement_type': 'extended_training'
        }

        # Add experiment
        new_exp_id = tracker.add_experiment(
            test_params,
            test_results,
            test_model_path,
            parent_id=test_parent_id,
            refinement_config=test_refinement_config
        )

        print(f"  [INFO] Created test experiment #{new_exp_id}")

        # Verify it was saved correctly
        new_exp = tracker.get_experiment_by_id(new_exp_id)
        if new_exp is None:
            print(f"  [FAIL] Could not retrieve newly created experiment")
            return False

        if new_exp.get('parent_id') != test_parent_id:
            print(f"  [FAIL] parent_id not saved correctly")
            print(f"    Expected: {test_parent_id}, Got: {new_exp.get('parent_id')}")
            return False

        if new_exp.get('refinement_config') != test_refinement_config:
            print(f"  [FAIL] refinement_config not saved correctly")
            print(f"    Expected: {test_refinement_config}")
            print(f"    Got: {new_exp.get('refinement_config')}")
            return False

        print(f"  [PASS] Experiment saved with parent_id and refinement_config")
        print(f"    Parent ID: {new_exp['parent_id']}")
        print(f"    Refinement config: {new_exp['refinement_config']}")

        # Test 4: get_refinements()
        print("\n[TEST 4] Testing get_refinements()")
        refinements = tracker.get_refinements(test_parent_id)

        if len(refinements) == 0:
            print(f"  [FAIL] get_refinements() returned empty list")
            return False

        if new_exp_id not in [r['id'] for r in refinements]:
            print(f"  [FAIL] New experiment not found in refinements list")
            return False

        print(f"  [PASS] Found {len(refinements)} refinement(s) of experiment #{test_parent_id}")
        for r in refinements:
            print(f"    - Experiment #{r['id']} (Success: {r['results']['success_rate']:.1%})")

        # Test 5: Verify experiments.json structure
        print("\n[TEST 5] Verifying experiments.json structure")

        # Read from temporary database instead of real file
        with open(temp_db, 'r') as f:
            data = json.load(f)

        # Find our test experiment in the raw JSON
        test_exp_in_json = None
        for exp in data['experiment_history']:
            if exp['id'] == new_exp_id:
                test_exp_in_json = exp
                break

        if test_exp_in_json is None:
            print(f"  [FAIL] Test experiment not found in experiments.json")
            return False

        if 'parent_id' not in test_exp_in_json:
            print(f"  [FAIL] parent_id field missing from JSON")
            return False

        if 'refinement_config' not in test_exp_in_json:
            print(f"  [FAIL] refinement_config field missing from JSON")
            return False

        print(f"  [PASS] experiments.json has correct structure")
        print(f"    Saved fields: parent_id, refinement_config")

        # Test 6: Backward compatibility (experiments without parent_id)
        print("\n[TEST 6] Testing backward compatibility")

        # Check that old experiments work fine
        old_exp = tracker.get_experiment_by_id(1)
        if old_exp.get('parent_id') is not None:
            print(f"  [WARN] Experiment #1 has parent_id (expected None for old experiments)")
        else:
            print(f"  [PASS] Old experiments don't have parent_id (backward compatible)")

        return True

    finally:
        # Cleanup temporary database file
        if os.path.exists(temp_db):
            os.remove(temp_db)
            print(f"\n[CLEANUP] Removed temporary database")


if __name__ == "__main__":
    print("\n")
    success = test_refinement_tracking()
    print("\n" + "="*80)
    if success:
        print("ALL TESTS PASSED".center(80))
        print("="*80)
        print("\nRefinement tracking is working correctly!")
        print("\nYou can now use:")
        print("  python run_experiment.py --refine <experiment_id> --train-steps 1000000")
        print("  python refine_top_experiments.py --top 10 --train-steps 1000000")
        sys.exit(0)
    else:
        print("TESTS FAILED".center(80))
        print("="*80)
        sys.exit(1)
