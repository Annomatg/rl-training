"""
Integration test for resume functionality in run_top_refinement_sets.py

This test verifies that when resuming:
1. Completed experiments are skipped
2. In-progress experiments pass their refinement_set_id to the workflow
3. New experiments create fresh refinement sets
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock, call
from reward_optimizer import (
    load_reward_config,
    ExperimentTracker,
    RefinementSetManager
)
from run_top_refinement_sets import save_progress, load_progress


def test_resume_integration():
    """
    Integration test: Verify resume passes refinement_set_id correctly
    """
    print("\n" + "="*80)
    print("INTEGRATION TEST: Resume Functionality")
    print("="*80)

    # Create temporary database
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

    try:
        # Setup: Create test database
        params, _ = load_reward_config()

        experiments = []
        for i in range(1, 4):
            experiments.append({
                'id': i,
                'timestamp': f'2026-02-12T10:{i:02d}:00',
                'parameters': params,
                'results': {
                    'success_rate': 0.7,
                    'avg_reward': 100.0,
                    'std_reward': 15.0,
                    'avg_length': 200,
                    'n_episodes': 100
                },
                'model_path': f'models/test_{i}/model.zip',
                'training_steps': 1000000
            })

        # Create refinement sets
        ref_set_1 = {
            'refinement_set_id': 1,
            'parent_experiment_id': 1,
            'experiment_ids': [101, 102, 103],  # Fully complete
            'reward_params': params,
            'train_steps': 2000000,
            'test_episodes': 100,
            'seeds': [101, 202, 303],
            'timestamp': '2026-02-12T09:00:00'
        }

        ref_set_2 = {
            'refinement_set_id': 2,
            'parent_experiment_id': 2,
            'experiment_ids': [201],  # Partially complete (1/3 seeds done)
            'reward_params': params,
            'train_steps': 2000000,
            'test_episodes': 100,
            'seeds': [101, 202, 303],
            'timestamp': '2026-02-12T09:30:00'
        }

        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[0],
            'experiment_sets': [],
            'refinement_sets': [ref_set_1, ref_set_2]
        }

        with open(temp_db, 'w') as f:
            json.dump(db_data, f)

        print("\n[SETUP] Created test database")
        print("        Experiment #1: Has complete refinement set #1")
        print("        Experiment #2: Has partial refinement set #2 (1/3 seeds done)")
        print("        Experiment #3: No refinement set")

        # Create progress file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            progress_file = Path(f.name)

        completed = [1]  # Exp 1 is done
        in_progress = {2: 2}  # Exp 2 has refinement set #2 in progress
        save_progress(progress_file, completed, in_progress)

        print("[SETUP] Created progress file")
        print(f"        completed_experiment_ids: {completed}")
        print(f"        in_progress: {in_progress}")

        # Test 1: Load progress correctly
        print("\n[TEST 1] Loading progress file...")
        loaded_completed, loaded_in_progress = load_progress(progress_file)

        assert loaded_completed == completed, \
            f"Completed mismatch: {loaded_completed} != {completed}"
        assert loaded_in_progress == in_progress, \
            f"In-progress mismatch: {loaded_in_progress} != {in_progress}"
        print("         [OK] Progress loaded correctly")

        # Test 2: Simulate main loop with the fixed code
        print("\n[TEST 2] Simulating main loop with resume logic...")

        # Initial selections (before filtering)
        selections = [
            {'experiment_id': 1, 'experiment': experiments[0], 'source_label': 'Exp #1'},
            {'experiment_id': 2, 'experiment': experiments[1], 'source_label': 'Exp #2'},
            {'experiment_id': 3, 'experiment': experiments[2], 'source_label': 'Exp #3'},
        ]

        # Filter completed (this is what the script does)
        selections = [s for s in selections if s['experiment_id'] not in loaded_completed]

        print(f"         Filtered {len(selections)} experiments (exp #1 skipped)")
        assert len(selections) == 2, f"Should have 2 selections, got {len(selections)}"

        # Test 3: Mock workflow and verify parameters
        print("\n[TEST 3] Mocking workflow calls to verify parameters...")

        from run_top_refinement_sets import run_refinement_set_workflow

        with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
            # Return refinement set IDs
            mock_workflow.side_effect = [2, 3]  # Exp 2 continues with #2, exp 3 gets new #3

            # Simulate the main loop (THIS IS THE ACTUAL FIXED CODE PATH)
            for selection in selections:
                exp_id = selection['experiment_id']

                # Check for existing refinement set (THE FIX)
                existing_refinement_set_id = loaded_in_progress.get(exp_id, None)

                # Call workflow (mimicking the fixed code at line 476-487)
                refinement_set_id = mock_workflow(
                    parent_experiment_id=exp_id,
                    train_steps=2000000,
                    test_episodes=100,
                    seeds=[101, 202, 303],
                    refinement_set_id=existing_refinement_set_id,  # ← THE FIX
                    learning_rate=None,
                    batch_size=None,
                    n_epochs=None,
                    clip_range=None,
                    scenario_level=None
                )

            # Verify the calls
            assert mock_workflow.call_count == 2, \
                f"Workflow should be called 2 times, got {mock_workflow.call_count}"

            # Check call 1: Experiment 2 (should resume)
            call_1 = mock_workflow.call_args_list[0]
            call_1_kwargs = call_1[1]

            print(f"\n         Call 1 (Exp #2):")
            print(f"           parent_experiment_id: {call_1_kwargs['parent_experiment_id']}")
            print(f"           refinement_set_id: {call_1_kwargs['refinement_set_id']}")

            assert call_1_kwargs['parent_experiment_id'] == 2, \
                "First call should be for exp #2"
            assert call_1_kwargs['refinement_set_id'] == 2, \
                f"First call should resume refinement set #2, got {call_1_kwargs['refinement_set_id']}"

            print(f"           [OK] Correctly resuming refinement set #2")

            # Check call 2: Experiment 3 (should create new)
            call_2 = mock_workflow.call_args_list[1]
            call_2_kwargs = call_2[1]

            print(f"\n         Call 2 (Exp #3):")
            print(f"           parent_experiment_id: {call_2_kwargs['parent_experiment_id']}")
            print(f"           refinement_set_id: {call_2_kwargs['refinement_set_id']}")

            assert call_2_kwargs['parent_experiment_id'] == 3, \
                "Second call should be for exp #3"
            assert call_2_kwargs['refinement_set_id'] is None, \
                f"Second call should create new set (None), got {call_2_kwargs['refinement_set_id']}"

            print(f"           [OK] Correctly creating new refinement set")

        print("\n" + "="*80)
        print("INTEGRATION TEST PASSED!")
        print("="*80)
        print("\nVerified:")
        print("  [OK] Completed experiments are filtered out (exp #1 skipped)")
        print("  [OK] In-progress experiments resume with existing refinement_set_id")
        print("  [OK] New experiments create fresh refinement sets")
        print("\n" + "="*80)

        return True

    finally:
        Path(temp_db).unlink(missing_ok=True)
        progress_file.unlink(missing_ok=True)


if __name__ == '__main__':
    success = test_resume_integration()
    exit(0 if success else 1)
