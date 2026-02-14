"""
Unit tests for extracted resume logic (to be created during refactoring)

These tests define the expected behavior of the refactored code BEFORE
we do the refactoring. This is TDD (Test-Driven Development) approach.

The tests will initially fail because the functions don't exist yet.
After refactoring, they should all pass.
"""

import pytest
from typing import List, Dict, Tuple


# =============================================================================
# Test Target 1: plan_resume_actions()
# Pure function that determines what action to take for each experiment
# =============================================================================

def test_plan_resume_actions_no_progress():
    """Test planning when no progress file exists (fresh batch)"""
    from run_top_refinement_sets import plan_resume_actions

    selections = [
        {'experiment_id': 1, 'source_label': 'Exp #1'},
        {'experiment_id': 2, 'source_label': 'Exp #2'},
        {'experiment_id': 3, 'source_label': 'Exp #3'},
    ]

    completed_exp_ids = []
    in_progress = {}

    actions = plan_resume_actions(selections, completed_exp_ids, in_progress)

    # All should be 'new' actions
    assert len(actions) == 3
    assert all(a['action'] == 'new' for a in actions)
    assert all(a['refinement_set_id'] is None for a in actions)

    # Verify experiment IDs
    assert [a['experiment_id'] for a in actions] == [1, 2, 3]


def test_plan_resume_actions_with_completed():
    """Test planning when some experiments are already completed"""
    from run_top_refinement_sets import plan_resume_actions

    selections = [
        {'experiment_id': 1, 'source_label': 'Exp #1'},
        {'experiment_id': 2, 'source_label': 'Exp #2'},
        {'experiment_id': 3, 'source_label': 'Exp #3'},
    ]

    completed_exp_ids = [1]  # Exp 1 is done
    in_progress = {}

    actions = plan_resume_actions(selections, completed_exp_ids, in_progress)

    # Should only plan for exp 2 and 3 (exp 1 is filtered out)
    assert len(actions) == 2
    assert actions[0]['experiment_id'] == 2
    assert actions[0]['action'] == 'new'
    assert actions[1]['experiment_id'] == 3
    assert actions[1]['action'] == 'new'


def test_plan_resume_actions_with_in_progress():
    """Test planning when some experiments have in-progress refinement sets"""
    from run_top_refinement_sets import plan_resume_actions

    selections = [
        {'experiment_id': 1, 'source_label': 'Exp #1'},
        {'experiment_id': 2, 'source_label': 'Exp #2'},
        {'experiment_id': 3, 'source_label': 'Exp #3'},
    ]

    completed_exp_ids = [1]
    in_progress = {2: 42}  # Exp 2 has refinement set #42 in progress

    actions = plan_resume_actions(selections, completed_exp_ids, in_progress)

    # Exp 1: skipped (completed)
    # Exp 2: resume with refinement_set_id=42
    # Exp 3: new
    assert len(actions) == 2

    assert actions[0]['experiment_id'] == 2
    assert actions[0]['action'] == 'resume'
    assert actions[0]['refinement_set_id'] == 42

    assert actions[1]['experiment_id'] == 3
    assert actions[1]['action'] == 'new'
    assert actions[1]['refinement_set_id'] is None


def test_plan_resume_actions_all_completed():
    """Test planning when all experiments are already completed"""
    from run_top_refinement_sets import plan_resume_actions

    selections = [
        {'experiment_id': 1, 'source_label': 'Exp #1'},
        {'experiment_id': 2, 'source_label': 'Exp #2'},
    ]

    completed_exp_ids = [1, 2]  # Both done
    in_progress = {}

    actions = plan_resume_actions(selections, completed_exp_ids, in_progress)

    # No actions needed
    assert len(actions) == 0


def test_plan_resume_actions_mixed_scenario():
    """Test complex scenario with completed, in-progress, and new"""
    from run_top_refinement_sets import plan_resume_actions

    selections = [
        {'experiment_id': 1, 'source_label': 'Exp #1'},
        {'experiment_id': 2, 'source_label': 'Exp #2'},
        {'experiment_id': 3, 'source_label': 'Exp #3'},
        {'experiment_id': 4, 'source_label': 'Exp #4'},
        {'experiment_id': 5, 'source_label': 'Exp #5'},
    ]

    completed_exp_ids = [1, 3]  # 1 and 3 are done
    in_progress = {2: 10, 4: 20}  # 2 and 4 have in-progress sets

    actions = plan_resume_actions(selections, completed_exp_ids, in_progress)

    # Should plan for: 2 (resume), 4 (resume), 5 (new)
    assert len(actions) == 3

    # Exp 2: resume with set #10
    assert actions[0]['experiment_id'] == 2
    assert actions[0]['action'] == 'resume'
    assert actions[0]['refinement_set_id'] == 10

    # Exp 4: resume with set #20
    assert actions[1]['experiment_id'] == 4
    assert actions[1]['action'] == 'resume'
    assert actions[1]['refinement_set_id'] == 20

    # Exp 5: new
    assert actions[2]['experiment_id'] == 5
    assert actions[2]['action'] == 'new'
    assert actions[2]['refinement_set_id'] is None


# =============================================================================
# Test Target 2: ProgressTracker class
# Encapsulates progress tracking logic with clear API
# =============================================================================

def test_progress_tracker_initialization():
    """Test ProgressTracker initialization"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
        progress_file = Path(f.name)

    try:
        tracker = ProgressTracker(progress_file)

        # Initial state
        assert tracker.completed_experiment_ids == []
        assert tracker.in_progress == {}
        assert not tracker.has_progress()
    finally:
        progress_file.unlink(missing_ok=True)


def test_progress_tracker_load_existing():
    """Test loading existing progress file"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    import json
    from pathlib import Path

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        progress_file = Path(f.name)
        json.dump({
            'completed_experiment_ids': [1, 3, 5],
            'in_progress': {'2': 10, '4': 20},
            'timestamp': '2026-02-12T10:00:00'
        }, f)

    try:
        tracker = ProgressTracker(progress_file)
        tracker.load()

        assert tracker.completed_experiment_ids == [1, 3, 5]
        assert tracker.in_progress == {2: 10, 4: 20}
        assert tracker.has_progress()
    finally:
        progress_file.unlink(missing_ok=True)


def test_progress_tracker_mark_completed():
    """Test marking experiment as completed"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
        progress_file = Path(f.name)

    try:
        tracker = ProgressTracker(progress_file)

        # Initially empty
        assert len(tracker.completed_experiment_ids) == 0

        # Mark as completed
        tracker.mark_completed(experiment_id=42, refinement_set_id=10)

        # Should be in completed list
        assert 42 in tracker.completed_experiment_ids

        # Should NOT be in in_progress (even if it was there before)
        assert 42 not in tracker.in_progress

    finally:
        progress_file.unlink(missing_ok=True)


def test_progress_tracker_mark_in_progress():
    """Test marking experiment as in-progress"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
        progress_file = Path(f.name)

    try:
        tracker = ProgressTracker(progress_file)

        # Mark as in-progress
        tracker.mark_in_progress(experiment_id=42, refinement_set_id=10)

        # Should be in in_progress dict
        assert tracker.in_progress[42] == 10

        # Should NOT be in completed list
        assert 42 not in tracker.completed_experiment_ids

    finally:
        progress_file.unlink(missing_ok=True)


def test_progress_tracker_save_and_load():
    """Test save/load round-trip"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
        progress_file = Path(f.name)

    try:
        # Create and populate tracker
        tracker1 = ProgressTracker(progress_file)
        tracker1.mark_completed(experiment_id=1, refinement_set_id=10)
        tracker1.mark_in_progress(experiment_id=2, refinement_set_id=20)
        tracker1.save()

        # Load in new instance
        tracker2 = ProgressTracker(progress_file)
        tracker2.load()

        # Should match
        assert tracker2.completed_experiment_ids == [1]
        assert tracker2.in_progress == {2: 20}

    finally:
        progress_file.unlink(missing_ok=True)


def test_progress_tracker_cleanup():
    """Test cleanup removes progress file"""
    from run_top_refinement_sets import ProgressTracker
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as f:
        progress_file = Path(f.name)

    tracker = ProgressTracker(progress_file)
    tracker.mark_completed(experiment_id=1, refinement_set_id=10)
    tracker.save()

    # File should exist
    assert progress_file.exists()

    # Cleanup
    tracker.cleanup()

    # File should be gone
    assert not progress_file.exists()


# =============================================================================
# Test Runner
# =============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("UNIT TESTS FOR REFACTORED RESUME LOGIC")
    print("="*80)
    print("\nThese tests define the expected behavior BEFORE refactoring.")
    print("They will fail until the refactoring is complete.")
    print("\nRun with: pytest test_resume_logic_units.py -v")
    print("="*80 + "\n")

    # Try to run the tests
    pytest.main([__file__, '-v'])
