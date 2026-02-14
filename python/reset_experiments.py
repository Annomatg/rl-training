"""
Reset Experiments Script

Backs up current experiments and starts fresh.
Useful when switching vehicle types, reward functions, or starting new optimization campaigns.

Usage:
    python reset_experiments.py
    python reset_experiments.py --note "VehicleService with DefaultVehicle"
    python reset_experiments.py --no-backup
"""

import argparse
import json
import shutil
from pathlib import Path
from datetime import datetime

# Import path configuration
from path_utils import PathConfig


def reset_experiments(backup=True, note=None):
    """
    Reset experiments.json to empty state.

    Args:
        backup: Create backup before resetting
        note: Optional note to include in new experiments file
    """
    paths = PathConfig.get_instance()
    exp_file = paths.experiments_json

    # Create backup if requested
    if backup and exp_file.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = exp_file.parent / f"experiments_backup_{timestamp}.json"
        shutil.copy(exp_file, backup_file)
        print(f"[BACKUP] Created backup: {backup_file}")

    # Create fresh experiments file
    default_note = "Experiments reset - new optimization campaign"
    fresh_data = {
        "experiment_history": [],
        "best_experiment": None,
        "notes": note if note else default_note
    }

    with open(exp_file, 'w') as f:
        json.dump(fresh_data, f, indent=2)

    print(f"[RESET] experiments.json reset to empty state")
    if note:
        print(f"[NOTE] {note}")

    # Show stats from backup if it exists
    if backup and backup_file.exists():
        with open(backup_file, 'r') as f:
            old_data = json.load(f)
        n_experiments = len(old_data.get('experiment_history', []))
        best = old_data.get('best_experiment')
        if best:
            print(f"\n[INFO] Backed up {n_experiments} experiments")
            print(f"[INFO] Previous best: #{best['id']} with {best['results']['success_rate']:.1%} success")


def main():
    parser = argparse.ArgumentParser(
        description="Reset experiments for new optimization campaign",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Reset with backup and default note
  python reset_experiments.py

  # Reset with custom note
  python reset_experiments.py --note "VehicleService with DefaultVehicle config"

  # Reset without backup (careful!)
  python reset_experiments.py --no-backup
        """
    )

    parser.add_argument(
        '--note', '-n',
        type=str,
        help='Note to include in experiments file (describes new campaign)'
    )

    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Skip creating backup (not recommended)'
    )

    args = parser.parse_args()

    # Confirm if no backup requested
    if args.no_backup:
        response = input("Are you sure you want to reset without backup? (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled.")
            return

    reset_experiments(backup=not args.no_backup, note=args.note)
    print("\n[READY] Ready for new experiments!")


if __name__ == "__main__":
    main()
