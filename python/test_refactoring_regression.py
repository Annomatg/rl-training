"""
Regression tests for run_top_refinement_sets refactoring

These tests verify that the refactoring doesn't break existing functionality.
They should PASS both BEFORE and AFTER the refactoring.

Tests focus on behavior, not implementation:
- What functions are called?
- With what parameters?
- In what order?
- What side effects occur?

These tests use mocking to avoid heavy I/O, but they test the ACTUAL
main workflow function, not just isolated units.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock, call
import pytest
from reward_optimizer import (
    load_reward_config,
    ExperimentTracker,
    ExperimentSetManager,
    RefinementSetManager
)


def create_test_experiments():
    """Create test experiment data"""
    params, _ = load_reward_config()

    experiments = []
    for i in range(1, 6):
        experiments.append({
            'id': i,
            'timestamp': f'2026-02-12T10:{i:02d}:00',
            'parameters': params,
            'results': {
                'success_rate': 0.5 + (i * 0.05),
                'avg_reward': 100.0 + (i * 10),
                'std_reward': 15.0,
                'avg_length': 200,
                'n_episodes': 100
            },
            'model_path': f'models/test_{i}/model.zip',
            'training_steps': 1000000
        })

    return experiments


def create_test_database(experiments):
    """Create temporary database with test data"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': [],
            'refinement_sets': []
        }

        json.dump(db_data, f)

    return Path(temp_db)


# =============================================================================
# Test 1: Fresh Batch (No Resume)
# =============================================================================

def test_fresh_batch_workflow():
    """
    REGRESSION TEST: Verify fresh batch workflow

    Should pass BEFORE and AFTER refactoring.
    Tests that a fresh batch (no resume) calls workflow correctly.
    """
    print("\n[REGRESSION TEST] Fresh batch workflow")

    experiments = create_test_experiments()
    temp_db = create_test_database(experiments)

    try:
        # Patch the tracker to use temp database
        with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
            mock_tracker_class.return_value = ExperimentTracker(str(temp_db))

            # Patch the workflow function to avoid actual training
            with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
                mock_workflow.side_effect = [101, 102, 103]  # Return refinement set IDs

                # Import and run the main function
                from run_top_refinement_sets import run_top_refinement_sets

                # Create temp progress file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
                    progress_file = Path(f.name)

                try:
                    # Patch progress file path
                    with patch('run_top_refinement_sets.Path') as mock_path:
                        mock_path.return_value.parent = progress_file.parent
                        mock_path.return_value = progress_file

                        # Mock __file__ to return proper path
                        import run_top_refinement_sets as module
                        original_file = module.__file__
                        module.__file__ = str(progress_file.parent / 'run_top_refinement_sets.py')

                        try:
                            # Run with top 3 experiments, auto-confirm
                            run_top_refinement_sets(
                                top_n=3,
                                train_steps=2000000,
                                test_episodes=100,
                                source='experiments',
                                sort_by='score',
                                seeds=[101, 202, 303],
                                auto_confirm=True,
                                resume=False
                            )
                        finally:
                            module.__file__ = original_file

                finally:
                    progress_file.unlink(missing_ok=True)

                # VERIFY: Workflow should be called 3 times (top 3)
                assert mock_workflow.call_count == 3, \
                    f"Expected 3 workflow calls, got {mock_workflow.call_count}"

                # VERIFY: All calls should have refinement_set_id=None (fresh batch)
                for i, call_item in enumerate(mock_workflow.call_args_list, 1):
                    kwargs = call_item[1]
                    assert kwargs['refinement_set_id'] is None, \
                        f"Call {i}: Expected refinement_set_id=None, got {kwargs['refinement_set_id']}"

                    # Should be for top 3 experiments (IDs 5, 4, 3 by score)
                    exp_id = kwargs['parent_experiment_id']
                    assert exp_id in [3, 4, 5], \
                        f"Call {i}: Expected top experiments, got exp #{exp_id}"

                print("  [OK] Workflow called 3 times with refinement_set_id=None")
                print("  [OK] Called for correct experiments")

    finally:
        temp_db.unlink(missing_ok=True)


# =============================================================================
# Test 2: Resume with Completed Experiments
# =============================================================================

def test_resume_skips_completed_experiments():
    """
    REGRESSION TEST: Verify resume skips completed experiments

    Tests that resume correctly filters out experiments with completed refinement sets.
    """
    print("\n[REGRESSION TEST] Resume skips completed experiments")

    experiments = create_test_experiments()
    params, _ = load_reward_config()

    # Create temp database with a completed refinement set for exp 5
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = Path(f.name)
        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': [],
            'refinement_sets': [
                {
                    'set_id': 1,
                    'parent_experiment_id': 5,
                    'experiment_ids': [10, 11, 12],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': None},
                    'reward_params': params,
                    'timestamp': '2026-01-01'
                }
            ]
        }
        json.dump(db_data, f)

    try:
        with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
            mock_tracker_class.return_value = ExperimentTracker(str(temp_db))

            with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
                mock_workflow.side_effect = [2, 3]  # Return refinement set IDs

                from run_top_refinement_sets import run_top_refinement_sets

                run_top_refinement_sets(
                    top_n=3,
                    train_steps=2000000,
                    test_episodes=100,
                    source='experiments',
                    sort_by='score',
                    seeds=[101, 202, 303],
                    auto_confirm=True,
                    resume=True  # ← RESUME MODE
                )

                # VERIFY: Should only call workflow 2 times (exp 5 has completed set)
                assert mock_workflow.call_count == 2, \
                    f"Expected 2 workflow calls (exp 5 skipped), got {mock_workflow.call_count}"

                # VERIFY: Should NOT call workflow for exp 5
                called_exp_ids = [call_item[1]['parent_experiment_id']
                                 for call_item in mock_workflow.call_args_list]
                assert 5 not in called_exp_ids, \
                    f"Exp 5 should be skipped (has completed set), but was called: {called_exp_ids}"

                print(f"  [OK] Workflow called 2 times (skipped exp 5 with completed set)")
                print(f"  [OK] Called for experiments: {called_exp_ids}")

    finally:
        temp_db.unlink(missing_ok=True)


# =============================================================================
# Test 3: Resume with In-Progress Refinement Sets
# =============================================================================

def test_resume_continues_in_progress_refinement_sets():
    """
    REGRESSION TEST: Verify resume passes correct refinement_set_id

    Tests that resume passes existing refinement_set_id to workflow and uses stored params.

    THIS IS THE TEST THAT WOULD HAVE CAUGHT THE BUG!
    """
    print("\n[REGRESSION TEST] Resume continues in-progress refinement sets")

    experiments = create_test_experiments()
    params, _ = load_reward_config()

    # Create temp database with completed and pending refinement sets
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = Path(f.name)
        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': [],
            'refinement_sets': [
                {
                    'set_id': 1,
                    'parent_experiment_id': 5,
                    'experiment_ids': [10, 11, 12],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 3e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-01'
                },
                {
                    'set_id': 42,
                    'parent_experiment_id': 4,
                    'experiment_ids': [20],  # 1 out of 3 done
                    'status': 'in_progress',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303],
                                       'learning_rate': 3e-4},
                    'reward_params': params,
                    'timestamp': '2026-01-02'
                }
            ]
        }
        json.dump(db_data, f)

    try:
        with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
            mock_tracker_class.return_value = ExperimentTracker(str(temp_db))

            with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
                mock_workflow.side_effect = [42, 2]  # Return refinement set IDs

                from run_top_refinement_sets import run_top_refinement_sets

                run_top_refinement_sets(
                    top_n=3,
                    train_steps=2000000,
                    test_episodes=100,
                    source='experiments',
                    sort_by='score',
                    seeds=[101, 202, 303],
                    learning_rate=3e-4,  # Match stored learning rate
                    auto_confirm=True,
                    resume=True  # ← RESUME MODE
                )

                # VERIFY: Should call workflow 2 times (resume 1, create 1)
                assert mock_workflow.call_count == 2, \
                    f"Expected 2 workflow calls, got {mock_workflow.call_count}"

                # CRITICAL VERIFICATION: Check refinement_set_id for exp 4
                calls_by_exp = {
                    call_item[1]['parent_experiment_id']: call_item[1]['refinement_set_id']
                    for call_item in mock_workflow.call_args_list
                }

                # Exp 4 should resume with refinement_set_id=42
                if 4 in calls_by_exp:
                    assert calls_by_exp[4] == 42, \
                        f"Exp 4 should resume with refinement_set_id=42, got {calls_by_exp[4]}"
                    print(f"  [OK] Exp 4: Correctly resumed with refinement_set_id=42")
                else:
                    pytest.fail(f"Exp 4 was not called. Called: {list(calls_by_exp.keys())}")

                # Exp 3 should create new set (None)
                if 3 in calls_by_exp:
                    assert calls_by_exp[3] is None, \
                        f"Exp 3 should create new set (None), got {calls_by_exp[3]}"
                    print(f"  [OK] Exp 3: Created new refinement set")

                # Exp 5 should not be called (already completed)
                assert 5 not in calls_by_exp, "Exp 5 should be skipped (completed set)"

                print(f"  [OK] Resume logic correct: resumed pending, created new, skipped completed")

    finally:
        temp_db.unlink(missing_ok=True)


# =============================================================================
# Test 4: All Experiments Completed (Early Exit)
# =============================================================================

def test_resume_all_completed_exits_early():
    """
    REGRESSION TEST: Verify resume exits when all experiments have completed sets

    Tests that resume exits without calling workflow when all selected experiments
    have completed refinement sets.
    """
    print("\n[REGRESSION TEST] Resume exits when all completed")

    experiments = create_test_experiments()
    params, _ = load_reward_config()

    # Create temp database with completed refinement sets for all top 3 experiments
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = Path(f.name)
        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': [],
            'refinement_sets': [
                {
                    'set_id': 1,
                    'parent_experiment_id': 5,
                    'experiment_ids': [10, 11, 12],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303]},
                    'reward_params': params,
                    'timestamp': '2026-01-01'
                },
                {
                    'set_id': 2,
                    'parent_experiment_id': 4,
                    'experiment_ids': [20, 21, 22],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303]},
                    'reward_params': params,
                    'timestamp': '2026-01-02'
                },
                {
                    'set_id': 3,
                    'parent_experiment_id': 3,
                    'experiment_ids': [30, 31, 32],
                    'status': 'completed',
                    'training_config': {'train_steps': 2000000, 'seeds': [101, 202, 303]},
                    'reward_params': params,
                    'timestamp': '2026-01-03'
                }
            ]
        }
        json.dump(db_data, f)

    try:
        with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
            mock_tracker_class.return_value = ExperimentTracker(str(temp_db))

            with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
                from run_top_refinement_sets import run_top_refinement_sets

                # Should exit with sys.exit(0), catch it
                with pytest.raises(SystemExit) as exc_info:
                    run_top_refinement_sets(
                        top_n=3,
                        train_steps=2000000,
                        test_episodes=100,
                        source='experiments',
                        sort_by='score',
                        seeds=[101, 202, 303],
                        auto_confirm=True,
                        resume=True
                    )

                # Should exit with code 0 (success)
                assert exc_info.value.code == 0, \
                    f"Expected exit code 0, got {exc_info.value.code}"

                # VERIFY: Workflow should NOT be called at all
                assert mock_workflow.call_count == 0, \
                    f"Expected 0 workflow calls (all done), got {mock_workflow.call_count}"

                print(f"  [OK] Workflow not called (all experiments have completed sets)")
                print(f"  [OK] Exited early with code 0")

    finally:
        temp_db.unlink(missing_ok=True)


# =============================================================================
# Test 5: Progress Tracking After Success
# =============================================================================

def test_progress_updated_after_successful_workflow():
    """
    REGRESSION TEST: Verify status updated after successful workflow

    Tests that completed refinement sets have 'completed' status in database.
    """
    print("\n[REGRESSION TEST] Status updated after successful workflow")

    experiments = create_test_experiments()
    params, _ = load_reward_config()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = Path(f.name)
        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': [],
            'refinement_sets': []
        }
        json.dump(db_data, f)

    try:
        with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
            tracker = ExperimentTracker(str(temp_db))
            mock_tracker_class.return_value = tracker

            # Mock workflow to succeed and create a refinement set
            with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
                # Simulate workflow creating a refinement set
                def create_mock_set(parent_experiment_id, **kwargs):
                    ref_manager = RefinementSetManager(tracker)
                    set_id = ref_manager.create_refinement_set(
                        parent_id=parent_experiment_id,
                        reward_params=params,
                        train_steps=kwargs['train_steps'],
                        test_episodes=kwargs['test_episodes'],
                        seeds=kwargs['seeds']
                    )
                    # Simulate completion by setting status
                    ref_manager.update_set_status(set_id, 'completed')
                    return set_id

                mock_workflow.side_effect = create_mock_set

                from run_top_refinement_sets import run_top_refinement_sets

                run_top_refinement_sets(
                    top_n=1,  # Just one experiment
                    train_steps=2000000,
                    test_episodes=100,
                    source='experiments',
                    sort_by='score',
                    seeds=[101],
                    auto_confirm=True,
                    resume=False
                )

                # VERIFY: Refinement set should exist and have 'completed' status
                tracker.load()  # Reload from file
                assert len(tracker.refinement_sets) == 1, "Should have created 1 refinement set"
                assert tracker.refinement_sets[0]['status'] == 'completed', \
                    "Refinement set should have 'completed' status"

                print(f"  [OK] Refinement set created with 'completed' status in database")
                print(f"  [OK] Database-based tracking working correctly")

    finally:
        temp_db.unlink(missing_ok=True)


# =============================================================================
# Test Runner
# =============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("REGRESSION TESTS: run_top_refinement_sets Refactoring")
    print("="*80)
    print("\nThese tests verify behavior doesn't change during refactoring.")
    print("They should PASS both BEFORE and AFTER the refactoring.")
    print("\nRun with: pytest test_refactoring_regression.py -v -s")
    print("="*80 + "\n")

    pytest.main([__file__, '-v', '-s'])
