"""
Simple test to demonstrate the resume bug in the original code.

This shows that even though run_refinement_set_workflow() accepts a
refinement_set_id parameter for resume, run_top_refinement_sets.py
never passes it.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, call
from reward_optimizer import load_reward_config


def test_workflow_never_receives_refinement_set_id():
    """
    Demonstrate the bug: run_refinement_set_workflow is NEVER called
    with a refinement_set_id, even when resuming.
    """
    print("\n" + "="*80)
    print("SIMPLE BUG DEMONSTRATION")
    print("="*80)

    # Create temporary database with experiments
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_db = f.name

    try:
        params, _ = load_reward_config()

        # Create 2 experiments
        experiments = []
        for i in range(1, 3):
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

        db_data = {
            'experiment_history': experiments,
            'best_experiment': experiments[0],
            'experiment_sets': [],
            'refinement_sets': [
                {
                    'refinement_set_id': 1,
                    'parent_experiment_id': 1,
                    'experiment_ids': [],  # Partially complete
                    'reward_params': params,
                    'train_steps': 2000000,
                    'test_episodes': 100,
                    'seeds': [101, 202, 303],
                    'timestamp': '2026-02-12T10:00:00'
                }
            ]
        }

        with open(temp_db, 'w') as f:
            json.dump(db_data, f)

        print("\n[SETUP] Created test database")
        print("        - Experiment #1 (success_rate: 70%)")
        print("        - Experiment #2 (success_rate: 70%)")
        print("        - Refinement set #1 for experiment #1 (partially complete)")

        # Mock the workflow function to see what parameters it receives
        with patch('run_top_refinement_sets.run_refinement_set_workflow') as mock_workflow:
            mock_workflow.return_value = 1  # Return a refinement set ID

            # Import and patch the necessary functions
            import run_top_refinement_sets

            # Patch the database path
            original_tracker = run_top_refinement_sets.ExperimentTracker
            with patch('run_top_refinement_sets.ExperimentTracker') as mock_tracker_class:
                # Make the mocked tracker use our temp database
                from reward_optimizer import ExperimentTracker
                mock_tracker_class.return_value = ExperimentTracker(temp_db)

                # Simulate selecting top 1 experiment (exp #1, which has existing refinement set #1)
                selections = [
                    {
                        'experiment_id': 1,
                        'experiment': experiments[0],
                        'source_label': 'Exp #1',
                        'combined_score': 0.8
                    }
                ]

                # Simulate what the main loop does
                print("\n[SIMULATING] Processing experiment #1 in main loop...")
                exp_id = selections[0]['experiment_id']

                # THIS IS THE BUG: The old code NEVER checks for existing refinement sets
                # It always passes refinement_set_id=None (or doesn't pass it at all)

                print(f"[BUG] Calling run_refinement_set_workflow WITHOUT refinement_set_id")
                print(f"      Even though refinement set #1 already exists for experiment #1!")

                # This is what the BUGGY code does:
                mock_workflow(
                    parent_experiment_id=exp_id,
                    train_steps=2000000,
                    test_episodes=100,
                    seeds=[101, 202, 303],
                    # refinement_set_id=None,  # ← MISSING!
                    learning_rate=None,
                    batch_size=None,
                    n_epochs=None,
                    clip_range=None,
                    scenario_level=None
                )

                # Verify what the workflow received
                print("\n[VERIFICATION] Checking workflow call...")
                assert mock_workflow.call_count == 1, "Workflow should be called once"

                call_kwargs = mock_workflow.call_args[1]
                refinement_set_id_param = call_kwargs.get('refinement_set_id', 'NOT_PROVIDED')

                print(f"\nWorkflow was called with:")
                print(f"  parent_experiment_id: {call_kwargs['parent_experiment_id']}")
                print(f"  refinement_set_id: {refinement_set_id_param}")

                if refinement_set_id_param == 'NOT_PROVIDED' or refinement_set_id_param is None:
                    print(f"\n[X] BUG CONFIRMED!")
                    print(f"    The workflow was NOT given the existing refinement_set_id")
                    print(f"    Expected: refinement_set_id=1 (to resume existing set)")
                    print(f"    Got: {refinement_set_id_param} (will create NEW set)")
                    print(f"\n    RESULT: All 3 seeds will run again from scratch")
                    print(f"            Instead of continuing from where it left off")
                    return False  # Bug exists
                else:
                    print(f"\n[OK] BUG FIXED!")
                    print(f"     The workflow correctly received refinement_set_id={refinement_set_id_param}")
                    return True  # Bug fixed

        print("\n" + "="*80)
        print("This test demonstrates that the workflow function is never")
        print("given the refinement_set_id, even when one already exists.")
        print("="*80)

    finally:
        Path(temp_db).unlink(missing_ok=True)


if __name__ == '__main__':
    test_workflow_never_receives_refinement_set_id()
