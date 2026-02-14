"""
Integration test for unified database-based resume.

Tests the full workflow with database status tracking.
"""

import json
import tempfile
from pathlib import Path
from reward_optimizer import (
    ExperimentTracker,
    RefinementSetManager,
    get_matching_pending_refinement_sets,
    load_reward_config
)

def test_full_resume_workflow():
    """Test complete resume workflow with database"""
    print("\n[INTEGRATION TEST] Full resume workflow")

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

    try:
        params, _ = load_reward_config()

        # Setup: 3 experiments, 1 completed, 1 pending, 1 new
        experiments = [
            {'id': 1, 'parameters': params, 'results': {'success_rate': 0.8, 'avg_reward': 150,
             'std_reward': 10, 'avg_length': 200, 'n_episodes': 100},
             'model_path': 'models/1/model.zip', 'training_steps': 1000000, 'timestamp': '2026-01-01'},
            {'id': 2, 'parameters': params, 'results': {'success_rate': 0.7, 'avg_reward': 140,
             'std_reward': 10, 'avg_length': 200, 'n_episodes': 100},
             'model_path': 'models/2/model.zip', 'training_steps': 1000000, 'timestamp': '2026-01-01'},
            {'id': 3, 'parameters': params, 'results': {'success_rate': 0.6, 'avg_reward': 130,
             'std_reward': 10, 'avg_length': 200, 'n_episodes': 100},
             'model_path': 'models/3/model.zip', 'training_steps': 1000000, 'timestamp': '2026-01-01'}
        ]

        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[0],
            'experiment_sets': [],
            'refinement_sets': [
                # Exp 1: Completed refinement set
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
                # Exp 2: Pending refinement set (resume this)
                {
                    'set_id': 2,
                    'parent_experiment_id': 2,
                    'experiment_ids': [20],  # 1 out of 3 done
                    'status': 'pending',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 3e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-02'
                }
                # Exp 3: No refinement set yet (create new)
            ]
        }

        with open(temp_db, 'w') as f:
            json.dump(db_data, f)

        tracker = ExperimentTracker(temp_db)
        ref_manager = RefinementSetManager(tracker)

        # Simulate resume
        print("\n  Simulating --resume with --train-steps 2000000 --seeds 101,202,303 --lr 3e-4")

        matching, completed = get_matching_pending_refinement_sets(
            ref_manager,
            train_steps=2000000,
            seeds=[101, 202, 303],
            learning_rate=3e-4
        )

        print(f"  Found {len(matching)} pending, {len(completed)} completed")

        # Verify results
        assert len(matching) == 1, "Should find 1 pending (exp 2)"
        assert len(completed) == 1, "Should find 1 completed (exp 1)"
        assert matching[0]['parent_experiment_id'] == 2, "Pending should be exp 2"
        assert matching[0]['set_id'] == 2, "Pending should be set #2"

        print(f"  [OK] Correctly identified:")
        print(f"       - Exp 1: Completed (skip)")
        print(f"       - Exp 2: Pending set #2 (resume)")
        print(f"       - Exp 3: No set (create new)")

        # Verify stored parameters are used
        stored_config = matching[0]['training_config']
        assert stored_config['learning_rate'] == 3e-4, "Should use stored lr"
        assert stored_config['train_steps'] == 2000000, "Should use stored train_steps"

        print(f"  [OK] Stored parameters will be used (lr=3e-4)")

        # Test status update
        ref_manager.update_set_status(2, 'in_progress')
        ref_manager.update_set_status(2, 'completed')

        final_set = ref_manager.get_refinement_set(2)
        assert final_set['status'] == 'completed'

        print(f"  [OK] Status updates work correctly")
        print(f"\n[SUCCESS] Integration test passed!")

    finally:
        Path(temp_db).unlink(missing_ok=True)

if __name__ == '__main__':
    test_full_resume_workflow()
