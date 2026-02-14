"""
Migrate batch_refinement_progress.json to database status.

Run this ONCE before using new version if you have interrupted batches.
"""

import json
import sys
from pathlib import Path
from reward_optimizer import ExperimentTracker, RefinementSetManager

def migrate():
    """Migrate progress file to database"""
    progress_file = Path(__file__).parent / 'batch_refinement_progress.json'

    if not progress_file.exists():
        print("[INFO] No progress file found - nothing to migrate")
        return

    print("[MIGRATION] Found batch_refinement_progress.json")

    # Load progress file
    with open(progress_file, 'r') as f:
        progress = json.load(f)

    completed_exp_ids = progress.get('completed_experiment_ids', [])
    in_progress = progress.get('in_progress', {})

    print(f"[MIGRATION] Progress file contains:")
    print(f"  - {len(completed_exp_ids)} completed experiments")
    print(f"  - {len(in_progress)} in-progress refinement sets")

    # Load database
    tracker = ExperimentTracker()
    ref_manager = RefinementSetManager(tracker)

    # Find corresponding refinement sets and update status
    updates = 0

    for ref_set in tracker.refinement_sets:
        set_id = ref_set['set_id']
        parent_id = ref_set['parent_experiment_id']

        # Check if this set should be marked completed
        if parent_id in completed_exp_ids:
            if ref_set.get('status') != 'completed':
                ref_set['status'] = 'completed'
                updates += 1
                print(f"  [UPDATE] Set #{set_id} -> completed (parent #{parent_id})")

        # Check if this set is in progress
        elif parent_id in [int(k) for k in in_progress.keys()]:
            expected_set_id = in_progress[str(parent_id)]
            if set_id == expected_set_id:
                if ref_set.get('status') != 'in_progress':
                    ref_set['status'] = 'in_progress'
                    updates += 1
                    print(f"  [UPDATE] Set #{set_id} -> in_progress (parent #{parent_id})")

    if updates > 0:
        tracker.save()
        print(f"\n[SUCCESS] Updated {updates} refinement sets in database")
    else:
        print("\n[INFO] No updates needed")

    # Backup and delete progress file
    backup_file = progress_file.with_suffix('.json.backup')
    progress_file.rename(backup_file)
    print(f"\n[CLEANUP] Moved {progress_file.name} -> {backup_file.name}")
    print("[DONE] Migration complete!")

if __name__ == '__main__':
    migrate()
