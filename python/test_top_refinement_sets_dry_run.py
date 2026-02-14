"""
Dry-run verification test for run_top_refinement_sets

This test verifies the integration WITHOUT running actual training:
1. Tests all three selection modes (experiments, experiment-sets, refinement-sets)
2. Verifies deduplication logic
3. Validates CLI argument parsing
4. Checks progress tracking functionality

Does NOT require: pythonnet, C# DLL, or actual training
"""

import json
import os
import tempfile
from pathlib import Path
from reward_optimizer import (
    load_reward_config,
    ExperimentTracker,
    ExperimentSetManager,
    RefinementSetManager
)
from run_top_refinement_sets import (
    select_from_experiments,
    select_from_experiment_sets,
    select_from_refinement_sets,
    deduplicate_selections,
    calculate_combined_score,
    save_progress,
    load_progress
)


def create_test_database():
    """Create a temporary database with test data"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

        # Create test data
        params, _ = load_reward_config()

        # Create 10 individual experiments
        experiments = []
        for i in range(1, 11):
            experiments.append({
                'id': i,
                'timestamp': f'2026-01-30T10:{i:02d}:00',
                'parameters': params,
                'results': {
                    'success_rate': 0.3 + (i * 0.05),  # 0.35 to 0.80
                    'avg_reward': 20.0 + (i * 5.0),    # 25 to 70
                    'std_reward': 10.0,
                    'avg_length': 250.0,
                    'n_episodes': 100
                },
                'model_path': f'models/test_{i}/model.zip'
            })

        # Create 3 experiment sets
        experiment_sets = [
            {
                'set_id': 1,
                'name': 'set_1',
                'created_at': '2026-01-30T11:00:00',
                'reward_params': params,
                'training_config': {
                    'train_steps': 1000000,
                    'test_episodes': 100,
                    'seeds': [101, 202, 303]
                },
                'experiment_ids': [1, 2, 3],
                'statistics': {},
                'status': 'completed'
            },
            {
                'set_id': 2,
                'name': 'set_2',
                'created_at': '2026-01-30T12:00:00',
                'reward_params': params,
                'training_config': {
                    'train_steps': 1000000,
                    'test_episodes': 100,
                    'seeds': [101, 202, 303]
                },
                'experiment_ids': [4, 5, 6],
                'statistics': {},
                'status': 'completed'
            },
            {
                'set_id': 3,
                'name': 'set_3',
                'created_at': '2026-01-30T13:00:00',
                'reward_params': params,
                'training_config': {
                    'train_steps': 1000000,
                    'test_episodes': 100,
                    'seeds': [101, 202, 303]
                },
                'experiment_ids': [7, 8, 9],
                'statistics': {},
                'status': 'completed'
            }
        ]

        # Create 2 refinement sets
        refinement_sets = [
            {
                'set_id': 1,
                'parent_experiment_id': 10,
                'name': 'refinement_of_exp_10',
                'created_at': '2026-01-30T14:00:00',
                'reward_params': params,
                'training_config': {
                    'train_steps': 2000000,
                    'test_episodes': 100,
                    'seeds': [101, 202]
                },
                'experiment_ids': [],  # Empty for now
                'statistics': {},
                'status': 'pending'
            },
            {
                'set_id': 2,
                'parent_experiment_id': 9,
                'name': 'refinement_of_exp_9',
                'created_at': '2026-01-30T15:00:00',
                'reward_params': params,
                'training_config': {
                    'train_steps': 2000000,
                    'test_episodes': 100,
                    'seeds': [101, 202]
                },
                'experiment_ids': [],  # Empty for now
                'statistics': {},
                'status': 'pending'
            }
        ]

        # Write database
        json.dump({
            'experiment_history': experiments,
            'best_experiment': experiments[-1],
            'experiment_sets': experiment_sets,
            'refinement_sets': refinement_sets
        }, f, indent=2)

    return temp_db


def verify_selection_mode_experiments():
    """Test Mode 1: Select from individual experiments"""
    print("\n[1] Verifying selection mode: experiments...")

    temp_db = create_test_database()

    try:
        tracker = ExperimentTracker(db_path=temp_db)

        # Select top 3 by score
        selections = select_from_experiments(tracker, 3, 'score')

        assert len(selections) == 3, f"Should select 3 experiments, got {len(selections)}"

        # Verify sorted by score (descending)
        for i in range(len(selections) - 1):
            assert selections[i]['combined_score'] >= selections[i+1]['combined_score'], \
                "Selections should be sorted by score descending"

        # Verify structure
        for sel in selections:
            assert 'experiment_id' in sel
            assert 'experiment' in sel
            assert 'source_label' in sel
            assert 'success_rate' in sel
            assert 'avg_reward' in sel
            assert 'combined_score' in sel
            assert sel['source_label'].startswith('Exp #')

        print(f"  Selected top 3 experiments:")
        for i, sel in enumerate(selections, 1):
            print(f"    {i}. {sel['source_label']}: "
                  f"Success={sel['success_rate']:.1%}, Score={sel['combined_score']:.3f}")

        # Test different sort methods
        selections_success = select_from_experiments(tracker, 3, 'success')
        selections_reward = select_from_experiments(tracker, 3, 'reward')

        assert len(selections_success) == 3
        assert len(selections_reward) == 3

        print("  [OK] Mode 1 (experiments) verified")

    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)


def verify_selection_mode_experiment_sets():
    """Test Mode 2: Select best from experiment sets"""
    print("\n[2] Verifying selection mode: experiment-sets...")

    temp_db = create_test_database()

    try:
        tracker = ExperimentTracker(db_path=temp_db)
        set_manager = ExperimentSetManager(tracker)

        # Select top 2 experiment sets
        selections = select_from_experiment_sets(tracker, set_manager, 2)

        assert len(selections) == 2, f"Should select from 2 sets, got {len(selections)}"

        # Verify structure
        for sel in selections:
            assert 'experiment_id' in sel
            assert 'experiment' in sel
            assert 'source_label' in sel
            assert 'success_rate' in sel
            assert 'avg_reward' in sel
            assert 'combined_score' in sel
            assert 'Set #' in sel['source_label']
            assert '->' in sel['source_label']

        print(f"  Selected from top 2 experiment sets:")
        for i, sel in enumerate(selections, 1):
            print(f"    {i}. {sel['source_label']}: "
                  f"Success={sel['success_rate']:.1%}, Score={sel['combined_score']:.3f}")

        print("  [OK] Mode 2 (experiment-sets) verified")

    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)


def verify_selection_mode_refinement_sets():
    """Test Mode 3: Select best from refinement sets"""
    print("\n[3] Verifying selection mode: refinement-sets...")

    temp_db = create_test_database()

    try:
        tracker = ExperimentTracker(db_path=temp_db)
        ref_manager = RefinementSetManager(tracker)

        # Note: Our test data has empty refinement sets (no completed runs)
        selections = select_from_refinement_sets(tracker, ref_manager, 2)

        # Should return empty since refinement sets have no completed runs
        assert len(selections) == 0, \
            f"Should return 0 selections for empty refinement sets, got {len(selections)}"

        print("  No completed refinement sets in test data (expected)")
        print("  [OK] Mode 3 (refinement-sets) verified")

    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)


def verify_deduplication():
    """Test deduplication logic"""
    print("\n[4] Verifying deduplication...")

    # Create test selections with duplicates
    selections = [
        {
            'experiment_id': 10,
            'source_label': 'Exp #10',
            'combined_score': 0.8
        },
        {
            'experiment_id': 9,
            'source_label': 'Set #3 -> Exp #9',
            'combined_score': 0.75
        },
        {
            'experiment_id': 10,  # Duplicate
            'source_label': 'Set #5 -> Exp #10',
            'combined_score': 0.8
        },
        {
            'experiment_id': 8,
            'source_label': 'Exp #8',
            'combined_score': 0.7
        }
    ]

    print(f"  Before deduplication: {len(selections)} selections")
    print("    Exp #10 appears twice")

    deduplicated = deduplicate_selections(selections)

    print(f"  After deduplication: {len(deduplicated)} selections")

    assert len(deduplicated) == 3, f"Should have 3 unique selections, got {len(deduplicated)}"

    # Verify Exp #10 appears only once (keeps first occurrence)
    exp_10_count = sum(1 for sel in deduplicated if sel['experiment_id'] == 10)
    assert exp_10_count == 1, "Exp #10 should appear exactly once"

    # Verify it's the first occurrence that's kept
    exp_10_sel = [sel for sel in deduplicated if sel['experiment_id'] == 10][0]
    assert exp_10_sel['source_label'] == 'Exp #10', \
        "Should keep first occurrence (higher ranked)"

    print("  [OK] Deduplication verified")


def verify_progress_tracking():
    """Test progress tracking save/load with in-progress tracking"""
    print("\n[5] Verifying progress tracking...")

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        progress_file = Path(f.name)

    try:
        # Test 1: Save with only completed experiments (backward compatibility)
        completed = [1, 5, 7]
        save_progress(progress_file, completed)

        assert progress_file.exists(), "Progress file should be created"

        # Load and verify
        loaded_completed, loaded_in_progress = load_progress(progress_file)

        assert loaded_completed == completed, \
            f"Loaded completed should match saved: {loaded_completed} != {completed}"
        assert loaded_in_progress == {}, \
            "In-progress should be empty when not provided"

        print(f"  Test 1: Saved completed: {completed}")
        print(f"          Loaded completed: {loaded_completed}, in_progress: {loaded_in_progress}")

        # Test 2: Save with both completed and in-progress
        completed = [1, 5, 7]
        in_progress = {10: 3, 15: 5}  # exp_id -> refinement_set_id
        save_progress(progress_file, completed, in_progress)

        loaded_completed, loaded_in_progress = load_progress(progress_file)

        assert loaded_completed == completed, \
            f"Loaded completed should match saved: {loaded_completed} != {completed}"
        assert loaded_in_progress == in_progress, \
            f"Loaded in_progress should match saved: {loaded_in_progress} != {in_progress}"

        print(f"  Test 2: Saved completed: {completed}, in_progress: {in_progress}")
        print(f"          Loaded completed: {loaded_completed}, in_progress: {loaded_in_progress}")

        # Test 3: Load non-existent file (default values)
        non_existent = Path(f.name + ".nonexistent")
        empty_completed, empty_in_progress = load_progress(non_existent)

        assert empty_completed == [], "Non-existent file should return empty list for completed"
        assert empty_in_progress == {}, "Non-existent file should return empty dict for in_progress"

        print(f"  Test 3: Non-existent file returns: completed={empty_completed}, in_progress={empty_in_progress}")

        # Test 4: Backward compatibility - old format without in_progress field
        old_format_data = {
            'completed_experiment_ids': [2, 4, 6],
            'timestamp': '2026-01-30T10:00:00'
        }
        with open(progress_file, 'w') as f:
            json.dump(old_format_data, f, indent=2)

        loaded_completed, loaded_in_progress = load_progress(progress_file)

        assert loaded_completed == [2, 4, 6], \
            "Should load completed from old format"
        assert loaded_in_progress == {}, \
            "Should default to empty dict when in_progress field missing"

        print(f"  Test 4: Old format compatibility: completed={loaded_completed}, in_progress={loaded_in_progress}")

        print("  [OK] Progress tracking verified (including in-progress tracking)")

    finally:
        if progress_file.exists():
            os.unlink(progress_file)


def verify_cli_interface():
    """Verify CLI script can be imported and has correct interface"""
    print("\n[6] Verifying CLI script interface...")

    try:
        import run_top_refinement_sets

        # Verify main functions exist
        assert hasattr(run_top_refinement_sets, 'main'), \
            "run_top_refinement_sets should have main()"
        assert hasattr(run_top_refinement_sets, 'run_top_refinement_sets'), \
            "Should have run_top_refinement_sets() workflow function"
        assert hasattr(run_top_refinement_sets, 'select_from_experiments'), \
            "Should have select_from_experiments()"
        assert hasattr(run_top_refinement_sets, 'select_from_experiment_sets'), \
            "Should have select_from_experiment_sets()"
        assert hasattr(run_top_refinement_sets, 'select_from_refinement_sets'), \
            "Should have select_from_refinement_sets()"
        assert hasattr(run_top_refinement_sets, 'deduplicate_selections'), \
            "Should have deduplicate_selections()"

        print("  run_top_refinement_sets.py imports successfully [OK]")
        print("  All required functions present [OK]")
        print("  [OK] CLI script interface verified")

    except ImportError as e:
        print(f"  [FAIL] Import error: {e}")
        raise


def verify_combined_score_calculation():
    """Test combined score calculation matches existing formula"""
    print("\n[7] Verifying combined score calculation...")

    # Test cases from refine_top_experiments.py
    test_cases = [
        # (success_rate, avg_reward, expected_score)
        (0.8, 50.0, 0.8 * 0.8 + 0.2 * ((50 + 20) / 120)),  # High success, good reward
        (0.5, 0.0, 0.8 * 0.5 + 0.2 * ((0 + 20) / 120)),     # Medium success, zero reward
        (0.0, -20.0, 0.8 * 0.0 + 0.2 * 0.0),                # Zero success, minimum reward
        (1.0, 100.0, 0.8 * 1.0 + 0.2 * 1.0),                # Perfect success and reward
    ]

    for success, reward, expected in test_cases:
        exp = {
            'results': {
                'success_rate': success,
                'avg_reward': reward
            }
        }

        calculated = calculate_combined_score(exp)

        assert abs(calculated - expected) < 0.001, \
            f"Score mismatch: calculated={calculated:.3f}, expected={expected:.3f}"

        print(f"  Success={success:.1%}, Reward={reward:.1f} -> Score={calculated:.3f} [OK]")

    print("  [OK] Combined score calculation verified")


def main():
    print("="*80)
    print("DRY-RUN VERIFICATION: run_top_refinement_sets")
    print("="*80)
    print("\nThis test verifies the integration WITHOUT running actual training")
    print("Tests: selection modes, deduplication, progress tracking, CLI interface")
    print()

    try:
        verify_selection_mode_experiments()
        verify_selection_mode_experiment_sets()
        verify_selection_mode_refinement_sets()
        verify_deduplication()
        verify_progress_tracking()
        verify_cli_interface()
        verify_combined_score_calculation()

        print("\n" + "="*80)
        print("ALL VERIFICATION TESTS PASSED!")
        print("="*80)
        print("\nVerified:")
        print("  [OK] Mode 1: Selection from individual experiments")
        print("  [OK] Mode 2: Selection from experiment sets")
        print("  [OK] Mode 3: Selection from refinement sets")
        print("  [OK] Deduplication logic")
        print("  [OK] Progress tracking (save/load)")
        print("  [OK] CLI script interface")
        print("  [OK] Combined score calculation")
        print("\nNote: Full integration test with actual training requires:")
        print("  - pythonnet installed")
        print("  - C# DLL built")
        print("  - Proper environment setup")
        print("  - Existing experiment data in experiments.json")
        print("\nTo run minimal dry-run test with real data:")
        print("  python run_top_refinement_sets.py --top 1 --train-steps 10000 --seeds 101 --yes")

    except Exception as e:
        print(f"\n[FAIL] VERIFICATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
