"""Test get_matching_pending_sets unified function"""
import json
import tempfile
from pathlib import Path
from reward_optimizer import (
    ExperimentTracker,
    RefinementSetManager,
    get_matching_pending_sets,
    get_matching_pending_refinement_sets,
    load_reward_config
)

def test_unified_function():
    """Test the unified get_matching_pending_sets function"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

    try:
        params, _ = load_reward_config()

        # Create test refinement sets
        db_data = {
            'experiment_history': [
                {'id': 1, 'timestamp': '2026-01-01', 'parameters': params,
                 'results': {'success_rate': 0.8, 'avg_reward': 100, 'std_reward': 10,
                             'avg_length': 200, 'n_episodes': 100},
                 'model_path': 'models/1/model.zip', 'training_steps': 1000000}
            ],
            'best_experiment': None,
            'experiment_sets': [],
            'refinement_sets': [
                {
                    'set_id': 1,
                    'parent_experiment_id': 1,
                    'experiment_ids': [10, 11, 12],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 3e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-01'
                },
                {
                    'set_id': 2,
                    'parent_experiment_id': 1,
                    'experiment_ids': [20],
                    'status': 'pending',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 3e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-02'
                },
                {
                    'set_id': 3,
                    'parent_experiment_id': 1,
                    'experiment_ids': [],
                    'status': 'pending',
                    'training_config': {'train_steps': 5000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 1e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-03'
                }
            ]
        }

        with open(temp_db, 'w') as f:
            json.dump(db_data, f)

        tracker = ExperimentTracker(temp_db)
        ref_manager = RefinementSetManager(tracker)

        # Test 1: Direct use of unified function with refinement_sets list
        matching, completed = get_matching_pending_sets(
            tracker.refinement_sets,
            train_steps=2000000,
            seeds=[101, 202, 303],
            learning_rate=3e-4
        )

        assert len(matching) == 1, f"Expected 1 matching, got {len(matching)}"
        assert matching[0]['set_id'] == 2, "Should match set #2"
        assert len(completed) == 1, f"Expected 1 completed, got {len(completed)}"
        assert completed[0] == 1, "Should find completed set #1"

        print("[OK] Test 1: Unified function matched set #2, found completed set #1")

        # Test 2: Match without lr constraint (should match set #2)
        matching, completed = get_matching_pending_sets(
            tracker.refinement_sets,
            train_steps=2000000,
            seeds=[101, 202, 303],
            learning_rate=None  # Don't care about lr
        )

        assert len(matching) == 1, f"Expected 1 matching (only #2), got {len(matching)}"
        assert matching[0]['set_id'] == 2

        print("[OK] Test 2: Unified function matched set #2 with lr=None")

        # Test 3: No match (different train_steps)
        matching, completed = get_matching_pending_sets(
            tracker.refinement_sets,
            train_steps=10000000,
            seeds=[101, 202, 303]
        )

        assert len(matching) == 0, f"Expected 0 matching, got {len(matching)}"

        print("[OK] Test 3: Unified function found no match for different train_steps")

        # Test 4: Test the convenience wrapper
        matching, completed = get_matching_pending_refinement_sets(
            ref_manager,
            train_steps=2000000,
            seeds=[101, 202, 303],
            learning_rate=3e-4
        )
        assert len(matching) == 1 and len(completed) == 1
        print("[OK] Test 4: Convenience wrapper get_matching_pending_refinement_sets works")

        # Test 5: Test update_set_status
        ref_manager.update_set_status(2, 'in_progress')
        updated_set = ref_manager.get_refinement_set(2)
        assert updated_set['status'] == 'in_progress', "Status should be updated"

        print("[OK] Test 5: update_set_status works correctly")

        print("\n[SUCCESS] All unified function tests passed!")

    finally:
        Path(temp_db).unlink(missing_ok=True)

if __name__ == '__main__':
    test_unified_function()
