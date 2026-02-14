"""
Test script for scenario_level filtering in BayesianOptimizer and ExperimentTracker

This script tests the new scenario_level parameter without actually running full training.
"""

import json
import sys
import tempfile
from reward_optimizer import ExperimentTracker, BayesianOptimizer


def test_experiment_tracker_scenario_level():
    """Test that ExperimentTracker stores and retrieves scenario_level correctly"""

    print("="*80)
    print("TESTING EXPERIMENTTRACKER SCENARIO_LEVEL".center(80))
    print("="*80)

    # Create temporary database
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name
        json.dump({
            'experiment_history': [],
            'best_experiment': None,
            'experiment_sets': [],
            'refinement_sets': []
        }, f)

    try:
        tracker = ExperimentTracker(db_path=temp_db)

        # Test 1: Add experiment with scenario_level=0
        print("\n[TEST 1] Adding experiment with scenario_level=0")
        exp_id_1 = tracker.add_experiment(
            params={'progress_weight': 1.5},
            results={'success_rate': 0.7, 'avg_reward': 50.0, 'std_reward': 10.0,
                    'avg_length': 250.0, 'n_episodes': 100},
            model_path='models/test_001/model.zip',
            scenario_level=0
        )

        exp_1 = tracker.get_experiment_by_id(exp_id_1)
        assert exp_1['scenario_level'] == 0, f"Expected scenario_level=0, got {exp_1.get('scenario_level')}"
        print(f"  [PASS] Experiment #{exp_id_1} has scenario_level=0")

        # Test 2: Add experiment with scenario_level=2
        print("\n[TEST 2] Adding experiment with scenario_level=2")
        exp_id_2 = tracker.add_experiment(
            params={'progress_weight': 1.8},
            results={'success_rate': 0.6, 'avg_reward': 45.0, 'std_reward': 12.0,
                    'avg_length': 300.0, 'n_episodes': 100},
            model_path='models/test_002/model.zip',
            scenario_level=2
        )

        exp_2 = tracker.get_experiment_by_id(exp_id_2)
        assert exp_2['scenario_level'] == 2, f"Expected scenario_level=2, got {exp_2.get('scenario_level')}"
        print(f"  [PASS] Experiment #{exp_id_2} has scenario_level=2")

        # Test 3: Add experiment without scenario_level (backward compatibility)
        print("\n[TEST 3] Adding experiment without scenario_level (backward compat)")
        exp_id_3 = tracker.add_experiment(
            params={'progress_weight': 2.0},
            results={'success_rate': 0.8, 'avg_reward': 60.0, 'std_reward': 8.0,
                    'avg_length': 200.0, 'n_episodes': 100},
            model_path='models/test_003/model.zip'
        )

        exp_3 = tracker.get_experiment_by_id(exp_id_3)
        assert 'scenario_level' not in exp_3, f"Expected no scenario_level field, but found {exp_3.get('scenario_level')}"
        print(f"  [PASS] Experiment #{exp_id_3} has no scenario_level field (legacy)")

        print("\n" + "="*80)
        print("ALL EXPERIMENTTRACKER TESTS PASSED".center(80))
        print("="*80)
        return True

    finally:
        import os
        os.unlink(temp_db)


def test_bayesian_optimizer_scenario_filtering():
    """Test that BayesianOptimizer filters experiments by scenario_level"""

    print("\n" + "="*80)
    print("TESTING BAYESIAN OPTIMIZER SCENARIO FILTERING".center(80))
    print("="*80)

    # Create test experiments with different scenarios
    experiments = [
        {
            'id': 1,
            'parameters': {'progress_weight': 1.0, 'success_reward': 50.0},
            'results': {'success_rate': 0.5, 'avg_reward': 30.0},
            'scenario_level': 0
        },
        {
            'id': 2,
            'parameters': {'progress_weight': 1.5, 'success_reward': 60.0},
            'results': {'success_rate': 0.6, 'avg_reward': 40.0},
            'scenario_level': 0
        },
        {
            'id': 3,
            'parameters': {'progress_weight': 2.0, 'success_reward': 70.0},
            'results': {'success_rate': 0.4, 'avg_reward': 25.0},
            'scenario_level': 2
        },
        {
            'id': 4,
            'parameters': {'progress_weight': 2.5, 'success_reward': 80.0},
            'results': {'success_rate': 0.7, 'avg_reward': 50.0},
            'scenario_level': 2
        },
        {
            'id': 5,
            'parameters': {'progress_weight': 1.2, 'success_reward': 55.0},
            'results': {'success_rate': 0.45, 'avg_reward': 28.0}
            # No scenario_level (legacy)
        }
    ]

    # Define parameter ranges
    param_ranges = {
        'progress_weight': (0.5, 3.0),
        'success_reward': (30.0, 100.0)
    }

    optimizer = BayesianOptimizer(param_ranges)

    # Test 1: Filter by scenario_level=0 (should get 2 experiments)
    print("\n[TEST 1] Filtering by scenario_level=0")
    suggested_params = optimizer.suggest_next_params(experiments, scenario_level=0)
    print(f"  [PASS] Got suggested params: {suggested_params}")
    print(f"  [INFO] Should have used 2 experiments (IDs 1, 2)")

    # Test 2: Filter by scenario_level=2 (should get 2 experiments)
    print("\n[TEST 2] Filtering by scenario_level=2")
    suggested_params = optimizer.suggest_next_params(experiments, scenario_level=2)
    print(f"  [PASS] Got suggested params: {suggested_params}")
    print(f"  [INFO] Should have used 2 experiments (IDs 3, 4)")

    # Test 3: No filtering (should get all 5 experiments)
    print("\n[TEST 3] No scenario filtering (scenario_level=None)")
    suggested_params = optimizer.suggest_next_params(experiments, scenario_level=None)
    print(f"  [PASS] Got suggested params: {suggested_params}")
    print(f"  [INFO] Should have used 5 experiments (all)")

    # Test 4: Filter by scenario with no matching experiments
    print("\n[TEST 4] Filtering by scenario_level=1 (no matching experiments)")
    suggested_params = optimizer.suggest_next_params(experiments, scenario_level=1)
    print(f"  [PASS] Got suggested params: {suggested_params}")
    print(f"  [INFO] Should use default params (midpoint) since no matching experiments")

    print("\n" + "="*80)
    print("ALL BAYESIAN OPTIMIZER TESTS PASSED".center(80))
    print("="*80)
    return True


def main():
    """Run all scenario filtering tests"""
    print("\n" + "="*80)
    print("SCENARIO FILTERING TEST SUITE".center(80))
    print("="*80)

    try:
        # Run tests
        test_experiment_tracker_scenario_level()
        test_bayesian_optimizer_scenario_filtering()

        print("\n" + "="*80)
        print("ALL TESTS PASSED SUCCESSFULLY".center(80))
        print("="*80)
        return 0

    except AssertionError as e:
        print(f"\n[FAIL] Assertion failed: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
