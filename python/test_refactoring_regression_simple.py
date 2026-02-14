"""
Simplified regression tests for run_top_refinement_sets refactoring

These tests verify behavior doesn't change during refactoring.
They use a simpler mocking strategy that's easier to maintain.

Focus: Test the LOGIC, not the I/O
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock, call
import pytest


# =============================================================================
# Test 1: Fresh Batch - Verify Correct Parameters Passed to Workflow
# =============================================================================

def test_fresh_batch_passes_none_for_refinement_set_id():
    """
    REGRESSION TEST: Fresh batch should pass refinement_set_id=None

    Should pass BEFORE and AFTER refactoring.
    """
    print("\n[TEST 1] Fresh batch passes refinement_set_id=None")

    # Mock all the dependencies
    with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class, \
         patch('run_top_refinement_sets.ExperimentSetManager'), \
         patch('run_top_refinement_sets.RefinementSetManager'), \
         patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow, \
         patch('run_top_refinement_sets.load_progress') as mock_load, \
         patch('run_top_refinement_sets.save_progress'), \
         patch('run_top_refinement_sets.select_from_experiments') as mock_select:

        # Setup: Return 2 mock experiments
        mock_select.return_value = [
            {
                'experiment_id': 1,
                'experiment': {'results': {'success_rate': 0.8, 'avg_reward': 150}},
                'source_label': 'Exp #1',
                'success_rate': 0.8,
                'avg_reward': 150.0,
                'combined_score': 0.8
            },
            {
                'experiment_id': 2,
                'experiment': {'results': {'success_rate': 0.7, 'avg_reward': 140}},
                'source_label': 'Exp #2',
                'success_rate': 0.7,
                'avg_reward': 140.0,
                'combined_score': 0.7
            }
        ]

        # No progress (fresh batch)
        mock_load.return_value = ([], {})

        # Mock workflow returns
        mock_workflow.side_effect = [101, 102]

        # Run the function
        from run_top_refinement_sets import run_top_refinement_sets

        run_top_refinement_sets(
            top_n=2,
            train_steps=2000000,
            test_episodes=100,
            source='experiments',
            seeds=[101, 202],
            auto_confirm=True,
            resume=False
        )

        # VERIFY: Workflow called twice
        assert mock_workflow.call_count == 2, \
            f"Expected 2 calls, got {mock_workflow.call_count}"

        # VERIFY: Both calls should have refinement_set_id=None
        for i, call_item in enumerate(mock_workflow.call_args_list, 1):
            kwargs = call_item[1]
            assert kwargs['refinement_set_id'] is None, \
                f"Call {i}: Expected refinement_set_id=None, got {kwargs['refinement_set_id']}"

        print(f"  [OK] Workflow called 2 times")
        print(f"  [OK] All calls had refinement_set_id=None")


# =============================================================================
# Test 2: Resume with Completed - Verify Filtering
# =============================================================================

def test_resume_filters_completed_experiments():
    """
    REGRESSION TEST: Resume should skip completed experiments

    Should pass BEFORE and AFTER refactoring.
    """
    print("\n[TEST 2] Resume filters out completed experiments")

    with patch('run_top_refinement_sets.ExperimentTracker'), \
         patch('run_top_refinement_sets.ExperimentSetManager'), \
         patch('run_top_refinement_sets.RefinementSetManager'), \
         patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow, \
         patch('run_top_refinement_sets.load_progress') as mock_load, \
         patch('run_top_refinement_sets.save_progress'), \
         patch('run_top_refinement_sets.select_from_experiments') as mock_select:

        # Setup: Return 3 experiments
        mock_select.return_value = [
            {'experiment_id': 1, 'experiment': {'results': {'success_rate': 0.8, 'avg_reward': 150}},
             'source_label': 'Exp #1', 'success_rate': 0.8, 'avg_reward': 150.0, 'combined_score': 0.8},
            {'experiment_id': 2, 'experiment': {'results': {'success_rate': 0.7, 'avg_reward': 140}},
             'source_label': 'Exp #2', 'success_rate': 0.7, 'avg_reward': 140.0, 'combined_score': 0.7},
            {'experiment_id': 3, 'experiment': {'results': {'success_rate': 0.6, 'avg_reward': 130}},
             'source_label': 'Exp #3', 'success_rate': 0.6, 'avg_reward': 130.0, 'combined_score': 0.6},
        ]

        # Progress: Exp 1 is completed
        mock_load.return_value = ([1], {})

        mock_workflow.side_effect = [102, 103]

        from run_top_refinement_sets import run_top_refinement_sets

        run_top_refinement_sets(
            top_n=3,
            train_steps=2000000,
            test_episodes=100,
            source='experiments',
            seeds=[101, 202],
            auto_confirm=True,
            resume=True  # RESUME MODE
        )

        # VERIFY: Only called for exp 2 and 3 (exp 1 filtered out)
        assert mock_workflow.call_count == 2, \
            f"Expected 2 calls (exp 1 skipped), got {mock_workflow.call_count}"

        # Verify which experiments were called
        called_exp_ids = [call_item[1]['parent_experiment_id']
                         for call_item in mock_workflow.call_args_list]

        assert 1 not in called_exp_ids, \
            f"Exp 1 should be skipped, but was called: {called_exp_ids}"
        assert 2 in called_exp_ids, \
            f"Exp 2 should be called: {called_exp_ids}"
        assert 3 in called_exp_ids, \
            f"Exp 3 should be called: {called_exp_ids}"

        print(f"  [OK] Exp 1 correctly skipped (completed)")
        print(f"  [OK] Exp 2 and 3 called")


# =============================================================================
# Test 3: Resume with In-Progress - THE CRITICAL TEST
# =============================================================================

def test_resume_passes_correct_refinement_set_id():
    """
    REGRESSION TEST: Resume should pass existing refinement_set_id

    THIS IS THE TEST THAT WOULD HAVE CAUGHT THE BUG!

    Should pass BEFORE and AFTER refactoring.
    """
    print("\n[TEST 3] Resume passes correct refinement_set_id for in-progress experiments")

    with patch('run_top_refinement_sets.ExperimentTracker'), \
         patch('run_top_refinement_sets.ExperimentSetManager'), \
         patch('run_top_refinement_sets.RefinementSetManager'), \
         patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow, \
         patch('run_top_refinement_sets.load_progress') as mock_load, \
         patch('run_top_refinement_sets.save_progress'), \
         patch('run_top_refinement_sets.select_from_experiments') as mock_select:

        # Setup: Return 3 experiments
        mock_select.return_value = [
            {'experiment_id': 1, 'experiment': {'results': {'success_rate': 0.8, 'avg_reward': 150}},
             'source_label': 'Exp #1', 'success_rate': 0.8, 'avg_reward': 150.0, 'combined_score': 0.8},
            {'experiment_id': 2, 'experiment': {'results': {'success_rate': 0.7, 'avg_reward': 140}},
             'source_label': 'Exp #2', 'success_rate': 0.7, 'avg_reward': 140.0, 'combined_score': 0.7},
            {'experiment_id': 3, 'experiment': {'results': {'success_rate': 0.6, 'avg_reward': 130}},
             'source_label': 'Exp #3', 'success_rate': 0.6, 'avg_reward': 130.0, 'combined_score': 0.6},
        ]

        # Progress: Exp 1 completed, Exp 2 has refinement set #42 in progress
        mock_load.return_value = ([1], {2: 42})

        mock_workflow.side_effect = [42, 103]

        from run_top_refinement_sets import run_top_refinement_sets

        run_top_refinement_sets(
            top_n=3,
            train_steps=2000000,
            test_episodes=100,
            source='experiments',
            seeds=[101, 202],
            auto_confirm=True,
            resume=True  # RESUME MODE
        )

        # VERIFY: Called twice (exp 1 skipped)
        assert mock_workflow.call_count == 2, \
            f"Expected 2 calls, got {mock_workflow.call_count}"

        # Build map of exp_id -> refinement_set_id
        calls_by_exp = {
            call_item[1]['parent_experiment_id']: call_item[1]['refinement_set_id']
            for call_item in mock_workflow.call_args_list
        }

        # CRITICAL: Exp 2 should resume with refinement_set_id=42
        assert 2 in calls_by_exp, \
            f"Exp 2 should be called: {list(calls_by_exp.keys())}"
        assert calls_by_exp[2] == 42, \
            f"Exp 2 should resume with refinement_set_id=42, got {calls_by_exp[2]}"

        # Exp 3 should create new (refinement_set_id=None)
        assert 3 in calls_by_exp, \
            f"Exp 3 should be called: {list(calls_by_exp.keys())}"
        assert calls_by_exp[3] is None, \
            f"Exp 3 should create new (None), got {calls_by_exp[3]}"

        print(f"  [OK] Exp 1 skipped (completed)")
        print(f"  [OK] Exp 2 resumed with refinement_set_id=42")
        print(f"  [OK] Exp 3 created new refinement set")


# =============================================================================
# Test 4: All Completed - Early Exit
# =============================================================================

def test_resume_all_completed_exits():
    """
    REGRESSION TEST: Resume should exit when all experiments completed

    Should pass BEFORE and AFTER refactoring.
    """
    print("\n[TEST 4] Resume exits when all experiments completed")

    with patch('run_top_refinement_sets.ExperimentTracker'), \
         patch('run_top_refinement_sets.ExperimentSetManager'), \
         patch('run_top_refinement_sets.RefinementSetManager'), \
         patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow, \
         patch('run_top_refinement_sets.load_progress') as mock_load, \
         patch('run_top_refinement_sets.save_progress'), \
         patch('run_top_refinement_sets.select_from_experiments') as mock_select:

        # Setup: Return 2 experiments
        mock_select.return_value = [
            {'experiment_id': 1, 'experiment': {'results': {'success_rate': 0.8, 'avg_reward': 150}},
             'source_label': 'Exp #1', 'success_rate': 0.8, 'avg_reward': 150.0, 'combined_score': 0.8},
            {'experiment_id': 2, 'experiment': {'results': {'success_rate': 0.7, 'avg_reward': 140}},
             'source_label': 'Exp #2', 'success_rate': 0.7, 'avg_reward': 140.0, 'combined_score': 0.7},
        ]

        # Progress: Both completed
        mock_load.return_value = ([1, 2], {})

        from run_top_refinement_sets import run_top_refinement_sets

        # Should exit with sys.exit(0)
        with pytest.raises(SystemExit) as exc_info:
            run_top_refinement_sets(
                top_n=2,
                train_steps=2000000,
                test_episodes=100,
                source='experiments',
                seeds=[101, 202],
                auto_confirm=True,
                resume=True
            )

        # VERIFY: Exited with code 0
        assert exc_info.value.code == 0, \
            f"Expected exit code 0, got {exc_info.value.code}"

        # VERIFY: Workflow never called
        assert mock_workflow.call_count == 0, \
            f"Expected 0 calls (all done), got {mock_workflow.call_count}"

        print(f"  [OK] Exited early with code 0")
        print(f"  [OK] Workflow not called")


# =============================================================================
# Test Runner
# =============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("SIMPLIFIED REGRESSION TESTS")
    print("="*80)
    print("\nThese tests verify behavior before/after refactoring.")
    print("Run with: pytest test_refactoring_regression_simple.py -v -s")
    print("="*80 + "\n")

    pytest.main([__file__, '-v', '-s'])
